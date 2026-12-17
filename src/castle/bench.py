"""Throughput benchmark: training steps and search inference, eager or compiled.

    castle-bench                      # torch.compile (first steps include compilation)
    castle-bench --no-compile         # eager
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import torch

from . import log
from .encode import N_GLOB_FEAT, N_SQ_FEAT
from .model import ChessNet, count_params, param_groups
from .train import add_model_args, build_model


def _inputs(B: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    sq = torch.randint(0, 3, (B, 64, N_SQ_FEAT), dtype=torch.uint8, device=device)
    glob = torch.randint(0, 3, (B, N_GLOB_FEAT), dtype=torch.uint8, device=device)
    return sq, glob


logger = log.get(__name__)
RESULTS: list[tuple[str, object]] = []


def bench_train(model: ChessNet, B: int, steps: int, compile: bool, device: str) -> None:
    model.to(device).train()
    mu, de, nd = param_groups(model)
    groups: list[dict[str, Any]] = [{"params": de}, {"params": nd, "weight_decay": 0.0}]
    opts = [torch.optim.Muon(mu, lr=1e-4, adjust_lr_fn="match_rms_adamw"), torch.optim.AdamW(groups, lr=1e-4)]
    fwd = torch.compile(model) if compile else model
    sq, glob = _inputs(B, device)
    torch.cuda.reset_peak_memory_stats()
    warm = 3
    for i in range(warm + steps):
        if i == warm:
            torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast("cuda", torch.bfloat16):
            out = fwd(sq, glob)
            loss = sum(v.float().mean() for v in out.values() if v.is_floating_point())
        assert isinstance(loss, torch.Tensor)
        loss.backward()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / steps
    RESULTS.append((f"train B={B}", f"{B / dt:,.0f} pos/s, {dt * 1000:.0f} ms/step, "
                    f"peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB"))
    logger.info("%s: %s", *RESULTS[-1])


@torch.inference_mode()
def bench_infer(model: ChessNet, compile: bool, device: str) -> None:
    model.to(device, torch.bfloat16).eval()
    f = torch.compile(model.infer, mode="reduce-overhead", dynamic=False) if compile else model.infer
    for B in (1, 16, 64, 256, 512):
        sq, glob = _inputs(B, device)
        for _ in range(5):
            f(sq, glob)
        torch.cuda.synchronize()
        t0 = time.time()
        n = 30
        for _ in range(n):
            f(sq, glob)
        torch.cuda.synchronize()
        dt = (time.time() - t0) / n
        RESULTS.append((f"infer B={B}", f"{B / dt:,.0f} pos/s, {dt * 1000:.2f} ms/batch"))
        logger.info("%s: %s", *RESULTS[-1])


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark training and inference throughput.")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--device", default="cuda")
    add_model_args(ap)
    log.add_args(ap)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    model = build_model(args)
    model.trunk.grad_ckpt = args.grad_ckpt
    log.setup(args.log_file)
    log.header("castle-bench", [
        ("model", f"{count_params(model) / 1e6:.1f}M params, residual={args.residual}, block={args.attnres_block}"),
        ("compile", args.compile), ("grad_ckpt", args.grad_ckpt), ("batch", args.batch)])
    bench_train(model, args.batch, args.steps, args.compile, args.device)
    bench_infer(build_model(args), args.compile, args.device)
    log.summary("benchmark complete", RESULTS)


if __name__ == "__main__":
    main()
