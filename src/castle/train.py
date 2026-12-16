"""Training loop (supervised shards and/or self-play buffer).

Muon on the transformer sublayer matrices, AdamW on everything else, bf16
autocast, warmup-stable-decay schedule, optional torch.compile and
activation checkpointing.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .data import LabelConfig, SelfPlayStream, SupervisedStream, list_shards
from . import log
from .encode import POLICY_SIZE
from .model import (CKPT_DIR, ChessNet, ModelConfig, count_params, get_device, load_checkpoint, param_groups,
                    save_checkpoint)


@dataclass
class LossWeights:
    policy: float = 1.0
    wdl: float = 1.0
    q: float = 0.5
    ml: float = 0.1
    opp: float = 0.25
    threat: float = 0.25
    plan_recon: float = 0.5
    plan_commit: float = 0.25
    plan_prior: float = 0.25
    zloss: float = 1e-4


def legal_mask(legal: Tensor) -> Tensor:
    """(B, MAX_LEGAL) indices padded with -1 -> (B, POLICY_SIZE) bool."""
    # masked_fill, not idx[idx < 0] = ...: boolean indexing syncs the host (nonzero)
    idx = legal.long().masked_fill(legal < 0, POLICY_SIZE)  # padding goes to a dummy column
    mask = torch.zeros(legal.shape[0], POLICY_SIZE + 1, dtype=torch.bool, device=legal.device)
    mask.scatter_(1, idx, True)
    return mask[:, :POLICY_SIZE]


def _masked_mean(x: Tensor, mask: Tensor) -> Tensor:
    """Mean of x over mask, 0 when the mask is empty. No host sync, static shapes."""
    m = mask.to(x.dtype)
    return (x * m).sum() / m.sum().clamp(min=1)


def compute_losses(out: dict[str, Tensor], b: dict[str, Tensor], w: LossWeights,
                   label_smoothing: float = 0.05) -> tuple[Tensor, dict[str, Tensor]]:
    """Total loss and detached per-term logs.

    Logs stay on the device: reading them every step would sync the host with
    the GPU and stall the queue. Terms with no valid targets in the batch are 0.
    """
    logs: dict[str, Tensor] = {}
    terms: dict[str, Tensor] = {}

    raw = out["policy"].float()
    logits = raw.masked_fill(~legal_mask(b["legal"]), -1e4)
    target = b["policy"]
    terms["policy"] = -(target * logits.log_softmax(-1)).sum(-1).mean()
    terms["zloss"] = raw.logsumexp(-1).square().mean()
    logs["policy_top1"] = (logits.argmax(-1) == target.argmax(-1)).float().mean()

    for key in ("wdl", "q"):
        t = b[key] * (1 - label_smoothing) + label_smoothing / 3
        terms[key] = -(t * out[key].float().log_softmax(-1)).sum(-1).mean()
        # CE minus target entropy: comparable across shards with different label noise
        logs[f"{key}_kl"] = terms[key].detach() + (t * t.log()).sum(-1).mean()

    huber = F.huber_loss(out["ml"].float(), b["ml"] / 100, delta=0.1, reduction="none")
    terms["ml"] = _masked_mean(huber, b["ml"] >= 0)

    opp = b["opp"]
    ce = F.cross_entropy(out["opp"].float(), opp.clamp(min=0), reduction="none")
    terms["opp"] = _masked_mean(ce, opp >= 0)

    bce = F.binary_cross_entropy_with_logits(out["threat"].float(), b["threat"], reduction="none")
    terms["threat"] = _masked_mean(bce.mean(-1), b["threat_valid"] > 0)

    if "plan_recon" in out:
        P = out["plan_recon"].shape[1]
        tgt = b["pv"][:, :P].flatten()
        ce = F.cross_entropy(out["plan_recon"].float().flatten(0, 1), tgt.clamp(min=0), reduction="none")
        terms["plan_recon"] = _masked_mean(ce, tgt >= 0)
        terms["plan_commit"] = out["plan_commit"].float()
        terms["plan_prior"] = F.cross_entropy(out["plan_prior"].float(), out["plan_codes"].detach())
        n_codes = out["plan_prior"].shape[-1]
        logs["plan_codes_used"] = (torch.bincount(out["plan_codes"], minlength=n_codes) > 0).sum().float()

    total = sum(getattr(w, k) * v for k, v in terms.items())
    assert isinstance(total, Tensor)
    for k, v in terms.items():
        logs[k] = v.detach()
    logs["loss"] = total.detach()
    return total, logs


def wsd_lr(step: int, total: int, warmup: int, decay_frac: float) -> float:
    """Warmup-stable-decay multiplier: linear warmup, flat, linear decay to 0."""
    if step < warmup:
        return (step + 1) / warmup
    decay_start = int(total * (1 - decay_frac))
    if step < decay_start:
        return 1.0
    return max(0.0, (total - step) / max(1, total - decay_start))


def _to(b: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in b.items()}


def _loader(ds: Any, workers: int, pin: bool) -> DataLoader[Any]:
    return DataLoader(ds, batch_size=None, num_workers=workers, pin_memory=pin,
                      persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None)


def _autocast(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    """bf16 autocast where the backend supports it (CUDA, TPU, CPU), else fp32."""
    if torch.amp.autocast_mode.is_autocast_available(device.type):
        return torch.autocast(device.type, torch.bfloat16)
    return contextlib.nullcontext()


def build_model(args: argparse.Namespace) -> ChessNet:
    cfg = ModelConfig(
        d=args.d, layers=args.layers, heads=args.heads, ffn=args.ffn, ffn_mult=args.ffn_mult,
        residual=args.residual, attnres_block=args.attnres_block, smolgen=not args.no_smolgen,
        plan_codes=args.plan_codes, plan_dim=args.plan_dim, plan_plies=args.plan_plies,
    )
    return ChessNet(cfg)


@torch.no_grad()
def evaluate(model: ChessNet, loader: DataLoader[Any], device: torch.device, w: LossWeights) -> dict[str, float]:
    model.eval()
    sums: dict[str, Tensor] = {}
    n = 0
    for b in loader:
        b = _to(b, device)
        with _autocast(device):
            out = model(b["sq"], b["glob"], b["pv"] if model.plan is not None else None)
        _, logs = compute_losses(out, b, w)
        bs = len(b["sq"])
        for k, v in logs.items():
            sums[k] = sums[k] + v * bs if k in sums else v * bs
        n += bs
    model.train()
    return {f"val_{k}": v.item() / max(n, 1) for k, v in sums.items()}


def train(args: argparse.Namespace) -> Path:
    # Read at the first CUDA allocation. Without it the caching allocator fragments
    # (~0.9 GB reserved but unusable) and the first backward can OOM near 12 GB.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if args.accum < 1 or args.batch % args.accum:
        raise SystemExit(f"--batch {args.batch} must split into --accum {args.accum} equal micro-batches")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = get_device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = LossWeights(**{f.name: getattr(args, f"w_{f.name}") for f in fields(LossWeights)})

    step = 0
    resume_state: dict[str, Any] | None = None
    if args.resume:
        model, resume_state = load_checkpoint(args.resume, "cpu")
        step = int(resume_state.get("step", 0))
        # Hyperparameters come from the CLI, not the checkpoint: flag silent changes.
        saved_args = resume_state.get("args", {})
        keys = ("steps", "batch", "lr", "wd", "warmup", "decay_frac", "clip",
                *(f"w_{f.name}" for f in fields(LossWeights)))
        if args.decay_frac == 0 and saved_args.get("decay_frac") == 0:
            keys = tuple(k for k in keys if k != "steps")  # flat schedule: extending the run is expected
        for k in keys:
            if k in saved_args and saved_args[k] != getattr(args, k):
                print(f"warning: --{k.replace('_', '-')} is {getattr(args, k)} but the run used {saved_args[k]}")
    else:
        model = build_model(args)
        if args.init:
            ck = torch.load(args.init, map_location="cpu", weights_only=False)
            missing, unexpected = model.load_state_dict(ck["model"], strict=False)
            print(f"init from {args.init}: {len(missing)} missing, {len(unexpected)} unexpected keys")
    model.to(device).train()
    model.trunk.grad_ckpt = args.grad_ckpt
    log.quiet()
    n_params = count_params(model)

    muon_p, decay_p, no_decay_p = param_groups(model)
    opt_muon = torch.optim.Muon(muon_p, lr=args.lr, weight_decay=args.wd, adjust_lr_fn="match_rms_adamw")
    opt_adam = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.wd}, {"params": no_decay_p, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), fused=device.type == "cuda",
    )
    optimizers = [opt_muon, opt_adam]
    if resume_state is not None and "optim" in resume_state:
        for o, s in zip(optimizers, resume_state["optim"]):
            o.load_state_dict(s)
    for o in optimizers:
        for g in o.param_groups:
            g["base_lr"] = args.lr

    fwd = torch.compile(model) if args.compile else model
    loss_fn = torch.compile(compute_losses) if args.compile else compute_losses

    # Data.
    sup_iter: Iterator[dict[str, Tensor]] | None = None
    sp_iter: Iterator[dict[str, Tensor]] | None = None
    val_loader = None
    lc = LabelConfig(args.wdl_a, args.wdl_b, args.policy_temp)
    pin = device.type == "cuda"
    if args.data:
        shards = list_shards(args.data)
        train_shards, val_shards = (shards[:-1], shards[-1:]) if len(shards) > 1 else (shards, shards)
        if len(shards) == 1:
            print("warning: only one shard, validation overlaps training data")
        sup_iter = iter(_loader(SupervisedStream(train_shards, args.batch, lc), args.workers, pin))
        val_loader = _loader(
            SupervisedStream(val_shards, args.batch, lc, sequential=True, limit=args.val_positions),
            min(args.workers, 4), pin)
    if args.buffer:
        sp_iter = iter(_loader(SelfPlayStream(Path(args.buffer), args.batch, args.window, args.q_ratio),
                               args.workers, pin))
    if sup_iter is None and sp_iter is None:
        raise SystemExit("need --data and/or --buffer")

    log.header("castle-train", [
        ("model", f"{n_params / 1e6:.1f}M params, d={model.cfg.d}, layers={model.cfg.layers}, "
                  f"{model.cfg.residual}, ffn={model.cfg.ffn}"),
        ("device", f"{device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else "")),
        ("data", f"{args.data or '-'} | buffer {args.buffer or '-'}"),
        ("schedule", f"{args.steps:,} steps from {step:,}, batch {args.batch}, lr {args.lr:g}, "
                     f"warmup {args.warmup}, decay {args.decay_frac:g}"),
        ("options", f"compile={args.compile}, accum={args.accum}, grad_ckpt={args.grad_ckpt}, workers={args.workers}"),
        ("output", out_dir),
    ])
    metrics_path = out_dir / "metrics.jsonl"
    log_f = open(metrics_path, "a")
    tb = SummaryWriter(str(out_dir / "tb"), purge_step=step or None)
    start_step, t_start = step, time.time()
    last_train: dict[str, float] = {}
    last_val: dict[str, float] = {}
    saved: list[Path] = []
    final = out_dir / "latest.pt"
    bar = tqdm(total=args.steps, initial=step, unit="step", dynamic_ncols=True, smoothing=0.05,
               bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]{postfix}")
    try:
        _loop(args, model, fwd, loss_fn, optimizers, weights, device, sup_iter, sp_iter, val_loader, log_f, tb, bar,
              final, saved, start_step, last_train, last_val)
    except KeyboardInterrupt:
        bar.close()
        log_f.close()
        tb.close()
        if not saved and not args.resume:
            metrics_path.unlink(missing_ok=True)
            if not any(out_dir.iterdir()):
                out_dir.rmdir()
            print("\ninterrupted before the first checkpoint: partial run deleted")
        else:
            print(f"\ninterrupted: kept {saved[-1] if saved else final}. Continue with:\n"
                  f"  castle-train --resume {final} --out {out_dir} "
                  + (f"--data {args.data} " if args.data else "") + f"--steps {args.steps}"
                  + (" --compile" if args.compile else ""))
        raise SystemExit(130)
    bar.close()
    log_f.close()
    tb.close()
    elapsed = time.time() - t_start
    done = last_train.get("_step", step)
    rows: list[tuple[str, object]] = [
        ("steps", f"{int(done) - start_step:,} (now at {int(done):,})"),
        ("positions", f"{last_train.get('_seen', 0):,.0f}"),
        ("wall time", log.dur(elapsed)),
        ("throughput", f"{last_train.get('_seen', 0) / max(elapsed, 1e-9):,.0f} pos/s avg"),
        ("train loss", f"{last_train.get('loss', float('nan')):.4f} (policy {last_train.get('policy', 0):.3f}, "
                       f"top1 {last_train.get('policy_top1', 0):.3f}, wdl {last_train.get('wdl', 0):.3f})"),
    ]
    if last_val:
        rows.append(("val", " ".join(f"{k[4:]}={v:.4g}" for k, v in last_val.items() if k.startswith("val_"))))
    rows += [("checkpoint", final), ("metrics", metrics_path)]
    log.summary("training complete", rows)
    return final


def _loop(args: argparse.Namespace, model: ChessNet, fwd: Any, loss_fn: Any, optimizers: list[Any],
          weights: LossWeights,
          device: torch.device, sup_iter: Iterator[dict[str, Tensor]] | None,
          sp_iter: Iterator[dict[str, Tensor]] | None, val_loader: Any, log_f: Any, tb: SummaryWriter,
          bar: Any, final: Path,
          saved: list[Path], step: int, last_train: dict[str, float], last_val: dict[str, float]) -> None:
    t_last, n_last = time.time(), 0
    acc: dict[str, Tensor] = {}
    n_acc = 0
    n_seen = 0
    while step < args.steps:
        mult = wsd_lr(step, args.steps, args.warmup, args.decay_frac)
        for o in optimizers:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * mult

        use_sp = sp_iter is not None and (sup_iter is None or random.random() < args.mix)
        it = sp_iter if use_sp else sup_iter
        assert it is not None
        b = _to(next(it), device)
        # Gradient accumulation: the batch runs as `accum` equal micro-batches.
        logs: dict[str, Tensor] = {}
        for i in range(args.accum):
            mb = {k: v.chunk(args.accum)[i] for k, v in b.items()}
            with _autocast(device):
                out = fwd(mb["sq"], mb["glob"], mb["pv"] if model.plan is not None else None)
            loss, mlogs = loss_fn(out, mb, weights)
            (loss / args.accum).backward()
            for k, v in mlogs.items():
                logs[k] = logs[k] + v / args.accum if k in logs else v / args.accum
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        for o in optimizers:
            o.step()
            o.zero_grad(set_to_none=True)
        step += 1
        n_last += len(b["sq"])
        n_seen += len(b["sq"])
        bar.update(1)
        logs["grad_norm"] = gnorm.detach()
        for k, v in logs.items():
            acc[k] = acc[k] + v if k in acc else v
        n_acc += 1

        # Logs are read (one host sync) only here, never per step. A non-finite
        # loss is caught within log_every steps, and always before a save.
        if step % args.log_every == 0 or step == args.steps or step % args.save_every == 0:
            dt = time.time() - t_last
            rec = {k: v.item() / n_acc for k, v in acc.items()}
            if not math.isfinite(rec["loss"]):
                raise FloatingPointError(f"non-finite loss by step {step}: {rec}")
            rec.update(step=step, lr=args.lr * mult, pos_per_s=n_last / dt)
            bar.set_postfix_str(f"loss {rec['loss']:.3f} top1 {rec['policy_top1']:.3f} "
                                f"{rec['pos_per_s']:,.0f} pos/s", refresh=True)
            last_train.update(rec)
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            for k, v in rec.items():
                if k != "step":
                    tb.add_scalar(f"train/{k}", v, step)
            acc, n_acc, t_last, n_last = {}, 0, time.time(), 0

        if val_loader is not None and (step % args.eval_every == 0 or step == args.steps):
            rec = evaluate(model, val_loader, device, weights)
            rec["step"] = step
            last_val.update(rec)
            bar.write("eval  step %d  " % step + " ".join(f"{k[4:]}={v:.4g}" for k, v in rec.items()
                                                          if k.startswith("val_")))
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            for k, v in rec.items():
                if k.startswith("val_"):
                    tb.add_scalar(f"val/{k[4:]}", v, step)
            tb.flush()

        if step % args.save_every == 0 or step == args.steps:
            save_checkpoint(final, model, step=step, optim=[o.state_dict() for o in optimizers],
                            args=vars(args))
            save_checkpoint(final.parent / f"model_{step:07d}.pt", model, step=step)
            saved.append(final)
            bar.write(f"saved {final} (step {step:,})")
        last_train["_seen"] = n_seen
        last_train["_step"] = step


def add_model_args(ap: argparse.ArgumentParser) -> None:
    d = ModelConfig()
    g = ap.add_argument_group("model")
    g.add_argument("--d", type=int, default=d.d)
    g.add_argument("--layers", type=int, default=d.layers)
    g.add_argument("--heads", type=int, default=d.heads)
    g.add_argument("--ffn", choices=["relu2", "swiglu"], default=d.ffn)
    g.add_argument("--ffn-mult", type=float, default=d.ffn_mult)
    g.add_argument("--residual", choices=["attnres", "prenorm"], default=d.residual)
    g.add_argument("--attnres-block", type=int, default=d.attnres_block,
                   help="sublayers per AttnRes source, 1 = Full AttnRes")
    g.add_argument("--no-smolgen", action="store_true", help="no position-dependent attention bias (ablation)")
    g.add_argument("--plan-codes", type=int, default=d.plan_codes, help="0 disables the plan codebook")
    g.add_argument("--plan-dim", type=int, default=d.plan_dim)
    g.add_argument("--plan-plies", type=int, default=d.plan_plies)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train the chess network.")
    ap.add_argument("--data", default="data/evals", help="supervised shard directory (from castle-prep), '' for none")
    ap.add_argument("--buffer", help="self-play chunk directory")
    ap.add_argument("--mix", type=float, default=0.5, help="P(self-play batch) when both are given")
    ap.add_argument("--window", type=int, default=300_000, help="newest self-play positions to sample")
    ap.add_argument("--q-ratio", type=float, default=0.0,
                    help="self-play value target = q_ratio * search value + (1 - q_ratio) * game result")
    ap.add_argument("--out", default=f"{CKPT_DIR}/sup")
    ap.add_argument("--resume", help="continue a run (model + optimizer + step)")
    ap.add_argument("--init", help="start from these weights (new optimizer, non-strict)")
    ap.add_argument("--device", default="cuda", help="cuda, cpu or tpu (TorchTPU)")
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--accum", type=int, default=2,
                    help="micro-batches per step (batch/accum per forward); compiled batch 1024 needs ~15 GB")
    ap.add_argument("--lr", type=float, default=7e-4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--decay-frac", type=float, default=0.3)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True,
                    help="torch.compile the model (slow first step)")
    ap.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True,
                    help="activation checkpointing per sublayer (needed for batch 512+ in 12 GB)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--save-every", type=int, default=10000)
    ap.add_argument("--val-positions", type=int, default=50_000)
    ap.add_argument("--wdl-a", type=float, default=LabelConfig.wdl_a)
    ap.add_argument("--wdl-b", type=float, default=LabelConfig.wdl_b)
    ap.add_argument("--policy-temp", type=float, default=LabelConfig.policy_temp)
    for f in fields(LossWeights):
        ap.add_argument(f"--w-{f.name.replace('_', '-')}", dest=f"w_{f.name}", type=float, default=f.default)
    add_model_args(ap)
    return ap


def main() -> None:
    train(parser().parse_args())


if __name__ == "__main__":
    main()
