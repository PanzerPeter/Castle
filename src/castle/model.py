"""Deep-narrow square-token transformer with Attention Residuals.

Tokens: 1 global feature token + 64 square tokens.
Trunk: pre-norm blocks (attention with a smolgen position-dependent bias, then
a ReLU^2 or SwiGLU FFN). Residual aggregation is either standard PreNorm
(`residual="prenorm"`) or Attention Residuals (arXiv 2603.15031):

    h_l = sum_i softmax_i(w_l . RMSNorm(v_i)) * v_i

with one zero-initialised pseudo-query w_l per sublayer. `attnres_block`
sublayers are summed into one source (Block AttnRes); 1 means Full AttnRes.
The RMSNorm gain inside the kernel is folded into w_l, which is equivalent
and saves recomputing a normalised copy of every source per sublayer.

Heads: policy, WDL value, search-value (q), moves-left, opponent reply,
threat map, and an optional VQ plan codebook (rotation trick, arXiv 2410.06424).
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .encode import GLOB_SCALE, MIRROR, N_GLOB_FEAT, N_SQ_FEAT, POLICY_SIZE, SQ_SCALE

N_TOKENS = 65  # global + 64 squares
# Architecture generation. Bump it on an incompatible change: new checkpoints then
# default to checkpoints/v<VERSION>/, older generations stay in their own folders.
VERSION = 2
CKPT_DIR = f"checkpoints/v{VERSION}"


@dataclass
class ModelConfig:
    d: int = 288
    layers: int = 18
    heads: int = 9  # head size 32
    ffn: str = "relu2"  # "relu2" | "swiglu"
    ffn_mult: float = 4.0  # hidden = ffn_mult * d (swiglu uses 2/3 of that per branch)
    residual: str = "attnres"  # "attnres" | "prenorm"
    attnres_block: int = 6  # sublayers per AttnRes source (Block AttnRes); 1 = Full AttnRes
    smolgen: bool = True  # position-dependent attention bias (Leela BT nets)
    # Sizes are the lczero-training defaults (tfprocess.py smolgen_* options).
    smolgen_channels: int = 16
    smolgen_hidden: int = 128
    smolgen_gen: int = 128
    # v1 attention bias: a learned table over (file, rank) offsets, scaled per head by
    # the global token. Replaced by smolgen in v2; kept so v1 checkpoints still load.
    geo: bool = False
    policy_dim: int = 64
    head_hidden: int = 256
    plan_codes: int = 0  # 0 disables the plan codebook
    plan_dim: int = 64
    plan_plies: int = 6
    plan_layers: int = 2
    extra: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------- blocks


def _head_norm(x: Tensor, w: Tensor, eps: float = 1e-6) -> Tensor:
    """Per-head RMSNorm (QK-norm); faster than nn.RMSNorm for head_dim 32."""
    return x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps).to(x.dtype) * w.to(x.dtype)


class Smolgen(nn.Module):
    """Attention bias generated from the whole position, one (64, 64) map per head.

    Follows lczero-training (tfprocess.py smolgen_weights): per-square compression,
    flatten, two swish + LayerNorm layers, then a 64*64 projection shared by every
    layer (owned by the trunk and passed in).
    """

    def __init__(self, d: int, heads: int, channels: int, hidden: int, gen: int) -> None:
        super().__init__()
        self.heads, self.gen = heads, gen
        self.compress = nn.Linear(d, channels, bias=False)
        self.hidden = nn.Linear(64 * channels, hidden)
        # eps 1e-3 is the Keras LayerNormalization default used by the reference.
        self.hidden_norm = nn.LayerNorm(hidden, eps=1e-3)
        self.gen_from = nn.Linear(hidden, heads * gen)
        self.gen_norm = nn.LayerNorm(heads * gen, eps=1e-3)

    def forward(self, s: Tensor, shared: nn.Linear) -> Tensor:  # s: (B, 64, d)
        B = s.shape[0]
        h = self.hidden_norm(F.silu(self.hidden(self.compress(s).reshape(B, -1))))
        g = self.gen_norm(F.silu(self.gen_from(h))).view(B, self.heads, self.gen)
        out: Tensor = shared(g).view(B, self.heads, 64, 64)
        return out


def _rel_index() -> Tensor:
    sq = torch.arange(64)
    f, r = sq % 8, sq // 8
    df = f[None, :] - f[:, None] + 7
    dr = r[None, :] - r[:, None] + 7
    return (dr * 15 + df).long()  # (64, 64) in [0, 225)


class Attention(nn.Module):
    rel: Tensor

    def __init__(self, cfg: ModelConfig, pos_bias: bool) -> None:
        super().__init__()
        d, heads = cfg.d, cfg.heads
        self.h, self.hd = heads, d // heads
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.q_norm = nn.Parameter(torch.ones(self.hd))
        self.k_norm = nn.Parameter(torch.ones(self.hd))
        self.smolgen = (Smolgen(d, heads, cfg.smolgen_channels, cfg.smolgen_hidden, cfg.smolgen_gen)
                        if pos_bias and cfg.smolgen else None)
        self.geo = nn.Parameter(torch.zeros(heads, 225)) if pos_bias and cfg.geo else None
        self.gate = nn.Linear(d, heads) if self.geo is not None else None
        if self.geo is not None:
            self.register_buffer("rel", _rel_index(), persistent=False)

    def forward(self, x: Tensor, smol_gen: nn.Linear | None) -> Tensor:
        B, T, D = x.shape
        q = _head_norm(self.q(x).view(B, T, self.h, self.hd), self.q_norm).transpose(1, 2)
        k = _head_norm(self.k(x).view(B, T, self.h, self.hd), self.k_norm).transpose(1, 2)
        v = self.v(x).view(B, T, self.h, self.hd).transpose(1, 2)
        mask = None
        if self.smolgen is not None and smol_gen is not None:
            # Square-square bias only; the global token's row and column stay unbiased.
            mask = F.pad(self.smolgen(x[:, 1:], smol_gen), (1, 0, 1, 0)).to(q.dtype)
        elif self.geo is not None and self.gate is not None:
            bias = F.pad(self.geo[:, self.rel], (1, 0, 1, 0))  # (H, 65, 65), global row/col 0
            mask = ((1 + self.gate(x[:, 0]))[:, :, None, None] * bias).to(q.dtype)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out: Tensor = self.o(y.transpose(1, 2).reshape(B, T, D))
        return out


class FFN(nn.Module):
    def __init__(self, d: int, kind: str, mult: float) -> None:
        super().__init__()
        self.kind = kind
        if kind == "relu2":
            hidden = int(mult * d)
            self.up = nn.Linear(d, hidden, bias=False)
        elif kind == "swiglu":
            hidden = int(round(mult * d * 2 / 3 / 64)) * 64
            self.up = nn.Linear(d, hidden, bias=False)
            self.gate = nn.Linear(d, hidden, bias=False)
        else:
            raise ValueError(f"unknown ffn {kind!r}")
        self.down = nn.Linear(hidden, d, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        if self.kind == "relu2":
            h = F.relu(self.up(x)).square()
        else:
            h = F.silu(self.gate(x)) * self.up(x)
        out: Tensor = self.down(h)
        return out


class DepthAttention(nn.Module):
    """Softmax over earlier sources: one zero-init pseudo-query (AttnRes)."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.zeros(d))

    def forward(self, sources: list[Tensor], inv_rms: list[Tensor]) -> Tensor:
        # logits_i = w . (v_i / rms(v_i)); written as a loop so autograd keeps
        # references to the sources instead of a stacked copy per sublayer.
        # Elementwise product + sum (not a matmul) so autocast does not save a
        # down-cast copy of every source.
        return mix_sources([(v * self.w).sum(-1) * r for v, r in zip(sources, inv_rms)], sources)


def mix_sources(logits: list[Tensor], sources: list[Tensor]) -> Tensor:
    """Softmax over depth of per-source logits (B, T), then the weighted sum."""
    alpha = torch.stack(logits).float().softmax(0).to(sources[0].dtype)  # (K, B, T)
    h = alpha[0, ..., None] * sources[0]
    for a, v in zip(alpha[1:], sources[1:]):
        h = h + a[..., None] * v
    return h


def _inv_rms(v: Tensor, eps: float = 1e-6) -> Tensor:
    # Square in the input dtype with an fp32 accumulator, so autograd keeps a
    # reference to v instead of an upcast copy of every source.
    return torch.rsqrt(v.square().mean(-1, dtype=torch.float32) + eps).to(v.dtype)


class Trunk(nn.Module):
    def __init__(self, cfg: ModelConfig, n_layers: int, pos_bias: bool) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        self.subs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.smol_gen = nn.Linear(cfg.smolgen_gen, 64 * 64, bias=False) if pos_bias and cfg.smolgen else None
        for _ in range(n_layers):
            self.subs.append(Attention(cfg, pos_bias))
            self.norms.append(nn.RMSNorm(d))
            self.subs.append(FFN(d, cfg.ffn, cfg.ffn_mult))
            self.norms.append(nn.RMSNorm(d))
        self.attnres = cfg.residual == "attnres"
        if cfg.residual not in ("attnres", "prenorm"):
            raise ValueError(f"unknown residual {cfg.residual!r}")
        if self.attnres:
            self.depth = nn.ModuleList(DepthAttention(d) for _ in range(len(self.subs) + 1))
        self.out_norm = nn.RMSNorm(d)
        self.grad_ckpt = False  # recompute sublayers in backward to save activation memory

    def _call(self, j: int, x: Tensor) -> Tensor:
        sub = self.subs[j]
        out: Tensor = sub(x, self.smol_gen) if isinstance(sub, Attention) else sub(x)
        return out

    def _sub(self, j: int, h: Tensor) -> Tensor:
        norm = self.norms[j]
        if self.grad_ckpt and self.training and torch.is_grad_enabled():
            out: Tensor = checkpoint(lambda t: self._call(j, norm(t)), h, use_reentrant=False)
            return out
        return self._call(j, norm(h))

    def forward(self, x: Tensor) -> Tensor:
        if not self.attnres:
            for j in range(len(self.subs)):
                x = x + self._sub(j, x)
            out: Tensor = self.out_norm(x)
            return out

        if not torch.is_grad_enabled():
            return self._forward_inference(x)
        # A completed source's logits against every pseudo-query come from one
        # GEMM when it is sealed, instead of a fresh pass over it per sublayer
        # (quadratic in depth). Only the running partial block needs a new dot
        # product per sublayer. Same maths as DepthAttention.forward.
        S = self.cfg.attnres_block
        W = torch.stack([m.w for m in self.depth if isinstance(m, DepthAttention)])  # (n_sub + 1, D)

        def seal(v: Tensor) -> Tensor:
            return (v @ W.T.to(v.dtype)) * _inv_rms(v)[..., None]  # (B, T, n_sub + 1)

        sources, cached = [x], [seal(x)]
        partial: Tensor | None = None
        for j in range(len(self.subs)):
            logits = [c[..., j] for c in cached]
            if partial is None:
                h = mix_sources(logits, sources)
            else:
                p_logit = (partial * W[j]).sum(-1) * _inv_rms(partial)
                h = mix_sources(logits + [p_logit], sources + [partial])
            y = self._sub(j, h)
            partial = y if partial is None else partial + y
            if (j + 1) % S == 0:
                sources.append(partial)
                cached.append(seal(partial))
                partial = None
        if partial is not None:
            sources.append(partial)
            cached.append(seal(partial))
        out = self.out_norm(mix_sources([c[..., -1] for c in cached], sources))
        return out

    def _forward_inference(self, x: Tensor) -> Tensor:
        """Same maths as the training path without autograd.

        Sources live in one preallocated buffer (no per-sublayer stacking), and
        each completed source's logits against every later pseudo-query are
        computed once with a single GEMM (the two-phase idea of the paper).
        Only the running partial block needs a fresh logit per sublayer.
        """
        S, n_sub = self.cfg.attnres_block, len(self.subs)
        n_slots = 1 + -(-n_sub // S)
        B, T, D = x.shape
        W = torch.stack([m.w for m in self.depth if isinstance(m, DepthAttention)]).to(x.dtype)  # (n_sub+1, D)
        buf = x.new_empty((n_slots, B, T, D))
        logit = x.new_empty((n_slots, B, T, n_sub + 1))

        def seal(k: int) -> None:
            logit[k] = (buf[k] @ W.T) * _inv_rms(buf[k])[..., None]

        def mix(j: int, k: int, partial: bool) -> Tensor:
            lg = logit[:k, ..., j]
            V = buf[:k]
            if partial:
                p = buf[k]
                lg = torch.cat([lg, ((p @ W[j]) * _inv_rms(p))[None]])
                V = buf[: k + 1]
            alpha = lg.float().softmax(0).to(x.dtype)
            return torch.einsum("kbt,kbtd->btd", alpha, V)

        buf[0] = x
        seal(0)
        k, partial = 1, False
        for j in range(n_sub):
            y = self._call(j, self.norms[j](mix(j, k, partial)))
            if partial:
                buf[k] += y
            else:
                buf[k] = y
                partial = True
            if (j + 1) % S == 0:
                seal(k)
                k, partial = k + 1, False
        if partial:
            seal(k)
            k += 1
        out: Tensor = self.out_norm(mix(n_sub, k, False))
        return out


# ---------------------------------------------------------------- heads


class PolicyHead(nn.Module):
    """From-to logits via a query-key product, plus 72 under-promotion logits."""

    def __init__(self, d: int, dp: int) -> None:
        super().__init__()
        self.q = nn.Linear(d, dp)
        self.k = nn.Linear(d, dp)
        self.promo = nn.Linear(d, 9)
        self.scale = dp**-0.5

    def forward(self, s: Tensor) -> Tensor:  # s: (B, 64, d) in the mover's frame
        ft = (self.q(s) @ self.k(s).transpose(1, 2)) * self.scale
        promo = self.promo(s[:, 48:56])  # rank-7 from-squares, (B, 8, 9)
        return torch.cat([ft.flatten(1), promo.flatten(1)], 1)


class MLPHead(nn.Module):
    def __init__(self, d_in: int, hidden: int, out: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.SiLU(), nn.Linear(hidden, out))

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.net(x)
        return out


class RotationVQ(nn.Module):
    """Vector quantiser with the rotation trick and EMA codebook updates.

    Forward value equals the nearest code q. The gradient reaching the encoder
    output e is rotated and rescaled by sg(lambda R), lambda = |q| / |e|,
    with R the rotation taking e/|e| to q/|q| (Householder form, eq. in
    Fifty et al. 2024).
    """

    codebook: Tensor
    ema_count: Tensor
    ema_sum: Tensor

    def __init__(self, codes: int, dim: int, decay: float = 0.99, dead_frac: float = 0.03) -> None:
        super().__init__()
        self.codes, self.decay, self.dead_frac = codes, decay, dead_frac
        self.register_buffer("codebook", F.normalize(torch.randn(codes, dim), dim=-1))
        self.register_buffer("ema_count", torch.ones(codes))
        self.register_buffer("ema_sum", self.codebook.clone())

    @staticmethod
    def rotate(e: Tensor, q: Tensor, eps: float = 1e-6) -> Tensor:
        e_n = e.norm(dim=-1, keepdim=True)
        q_n = q.norm(dim=-1, keepdim=True)
        e_hat = (e / (e_n + eps)).detach()
        q_hat = (q / (q_n + eps)).detach()
        r = e_hat + q_hat
        r = (r / (r.norm(dim=-1, keepdim=True) + eps)).detach()
        lam = (q_n / (e_n + eps)).detach()
        re = (
            e
            - 2 * r * (r * e).sum(-1, keepdim=True)
            + 2 * q_hat * (e_hat * e).sum(-1, keepdim=True)
        )
        return lam * re

    def lookup(self, e: Tensor) -> Tensor:
        cb: Tensor = self.codebook
        d = e.float().square().sum(-1, keepdim=True) - 2 * e.float() @ cb.T + cb.square().sum(-1)
        return d.argmin(-1)

    def forward(self, e: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Returns (quantised with rotation-trick gradient, code indices, commitment loss).

        Encoder outputs and codes live on the unit sphere (cosine VQ): this stops
        small-norm encoder outputs at init from all snapping to one code.
        """
        e = F.normalize(e.float(), dim=-1)
        idx = self.lookup(e)
        q = self.codebook[idx].to(e.dtype)
        commit = F.mse_loss(e, q.detach())
        if self.training:
            self._ema_update(e.detach().float(), idx)
        return self.rotate(e, q), idx, commit

    @torch.no_grad()
    def _ema_update(self, e: Tensor, idx: Tensor) -> None:
        onehot = F.one_hot(idx, self.codes).float()
        count = onehot.sum(0)
        total = onehot.T @ e
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(count)
            torch.distributed.all_reduce(total)
        self.ema_count.mul_(self.decay).add_(count, alpha=1 - self.decay)
        self.ema_sum.mul_(self.decay).add_(total, alpha=1 - self.decay)
        n = self.ema_count.sum()
        self.codebook.copy_(F.normalize(self.ema_sum, dim=-1))
        # Restart dead codes from random encoder outputs of this batch.
        dead = self.ema_count < self.dead_frac * n / self.codes
        n_dead = int(dead.sum())
        if n_dead:
            pick = e[torch.randint(0, e.shape[0], (n_dead,), device=e.device)]
            self.codebook[dead] = pick
            self.ema_sum[dead] = pick * (n / self.codes)
            self.ema_count[dead] = n / self.codes


class PlanModule(nn.Module):
    """Discrete plan codes summarising the next `plan_plies` moves.

    encoder (training only): trunk global token + future move tokens -> z -> VQ
    decoder: trunk square tokens + code -> per-ply move logits in the mover's frame
    prior:   trunk global token -> distribution over codes
    """

    mirror: Tensor

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        d, P = cfg.d, cfg.plan_plies
        self.P = P
        self.move_emb = nn.Embedding(POLICY_SIZE + 1, d)  # last row = padding
        self.ply_emb = nn.Parameter(torch.zeros(P + 1, d))
        enc_cfg = ModelConfig(**{**asdict(cfg), "residual": "prenorm"})
        self.encoder = Trunk(enc_cfg, cfg.plan_layers, pos_bias=False)  # 7 tokens, not 64 squares
        self.to_z = nn.Linear(d, cfg.plan_dim)
        self.vq = RotationVQ(cfg.plan_codes, cfg.plan_dim)
        self.from_z = nn.Linear(cfg.plan_dim, d)
        self.dec_ply = nn.Parameter(torch.zeros(P, d))
        self.dec_norm = nn.RMSNorm(d)
        self.dec_policy = PolicyHead(d, cfg.policy_dim)
        self.prior = MLPHead(d, cfg.head_hidden, cfg.plan_codes)
        self.register_buffer("mirror", torch.as_tensor(MIRROR), persistent=False)

    def encode_plan(self, g: Tensor, pv: Tensor) -> Tensor:
        """g: (B, d) trunk global token (detached), pv: (B, P) move indices, -1 pad."""
        tok = self.move_emb(pv.clamp(min=-1) % (POLICY_SIZE + 1))  # -1 -> padding row
        x = torch.cat([g[:, None], tok], 1) + self.ply_emb
        z: Tensor = self.to_z(self.encoder(x)[:, 0])
        return z

    def decode(self, s: Tensor, zq: Tensor) -> Tensor:
        """s: (B, 64, d) square tokens, zq: (B, plan_dim) -> (B, P, POLICY_SIZE)."""
        base = s + self.from_z(zq)[:, None]
        out = []
        for p in range(self.P):
            x = self.dec_norm(base + self.dec_ply[p])
            if p % 2:  # opponent's moves are indexed in its own (mirrored) frame
                x = x[:, self.mirror]
            out.append(self.dec_policy(x))
        return torch.stack(out, 1)

    def code_policy(self, s: Tensor, codes: Tensor) -> Tensor:
        """First-ply logits for given code indices. s: (B, 64, d), codes: (B,)."""
        zq = self.vq.codebook[codes].to(s.dtype)  # unit-norm codes, as seen in training
        x = self.dec_norm(s + self.from_z(zq)[:, None] + self.dec_ply[0])
        out: Tensor = self.dec_policy(x)
        return out


# ---------------------------------------------------------------- network


class ChessNet(nn.Module):
    sq_scale: Tensor
    glob_scale: Tensor
    mirror: Tensor

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        self.piece_emb = nn.Embedding(13, d)
        self.sq_in = nn.Linear(N_SQ_FEAT - 1, d)
        self.sq_pos = nn.Parameter(torch.zeros(64, d))
        self.glob_in = nn.Linear(N_GLOB_FEAT, d)
        self.glob_tok = nn.Parameter(torch.zeros(d))
        self.register_buffer("sq_scale", torch.as_tensor(SQ_SCALE), persistent=False)
        self.register_buffer("glob_scale", torch.as_tensor(GLOB_SCALE), persistent=False)
        self.register_buffer("mirror", torch.as_tensor(MIRROR), persistent=False)
        self.trunk = Trunk(cfg, cfg.layers, pos_bias=True)

        self.policy = PolicyHead(d, cfg.policy_dim)
        self.opp = PolicyHead(d, cfg.policy_dim)
        self.value = MLPHead(2 * d, cfg.head_hidden, 3)
        self.q = MLPHead(2 * d, cfg.head_hidden, 3)
        self.ml = MLPHead(2 * d, cfg.head_hidden, 1)
        self.threat = nn.Linear(d, 1)
        self.plan = PlanModule(cfg) if cfg.plan_codes > 0 else None
        self._init_weights()

    def _init_weights(self) -> None:
        n_sub = 2 * self.cfg.layers
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                std = 0.02 / math.sqrt(n_sub) if name.endswith((".o", ".down")) else 0.02
                nn.init.normal_(m.weight, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def embed(self, sq: Tensor, glob: Tensor) -> Tensor:
        dt = self.sq_in.weight.dtype
        piece = sq[..., 0].long()
        num = (sq[..., 1:].float() * self.sq_scale.float()).to(dt)
        s = self.piece_emb(piece) + self.sq_in(num) + self.sq_pos
        g = self.glob_in((glob.float() * self.glob_scale.float()).to(dt)) + self.glob_tok
        return torch.cat([g[:, None], s], 1)

    def features(self, sq: Tensor, glob: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Trunk output split into (global token, square tokens, pooled context)."""
        x = self.trunk(self.embed(sq, glob))
        g, s = x[:, 0], x[:, 1:]
        ctx = torch.cat([g, s.mean(1)], -1)
        return g, s, ctx

    def forward(self, sq: Tensor, glob: Tensor, pv: Tensor | None = None) -> dict[str, Tensor]:
        g, s, ctx = self.features(sq, glob)
        out = {
            "policy": self.policy(s),
            "opp": self.opp(s[:, self.mirror]),
            "wdl": self.value(ctx),
            "q": self.q(ctx),
            "ml": self.ml(ctx).squeeze(-1),
            "threat": self.threat(s).squeeze(-1),
        }
        if self.plan is not None:
            out["plan_prior"] = self.plan.prior(g)
            if pv is not None:
                z = self.plan.encode_plan(g.detach(), pv[:, : self.cfg.plan_plies])
                zq, codes, commit = self.plan.vq(z)
                out["plan_recon"] = self.plan.decode(s, zq)
                out["plan_codes"] = codes
                out["plan_commit"] = commit
        return out

    @torch.no_grad()
    def infer(self, sq: Tensor, glob: Tensor) -> dict[str, Tensor]:
        """Search-time outputs only (policy, wdl, ml) plus trunk tensors for plan use."""
        g, s, ctx = self.features(sq, glob)
        out = {
            "policy": self.policy(s),
            "wdl": self.value(ctx),
            "ml": self.ml(ctx).squeeze(-1),
        }
        if self.plan is not None:
            out["plan_prior"] = self.plan.prior(g)
            out["squares"] = s
        return out


# ---------------------------------------------------------------- utilities


def param_groups(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
    """Split parameters into (muon, adamw_decay, adamw_no_decay).

    Muon: q/k/v/o and FFN weight matrices of the sublayers.
    AdamW with decay: other 2D weights (input projections, smolgen, heads).
    AdamW without decay: norms, biases, embeddings, pseudo-queries.
    """
    muon_ids: set[int] = set()
    for m in model.modules():
        if isinstance(m, (Attention, FFN)):
            for child in m.children():
                if isinstance(child, nn.Linear):
                    muon_ids.add(id(child.weight))
    linear = {id(m.weight) for m in model.modules() if isinstance(m, nn.Linear)}
    muon, decay, no_decay = [], [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if id(p) in muon_ids:
            muon.append(p)
        elif id(p) in linear:
            decay.append(p)
        else:
            no_decay.append(p)
    return muon, decay, no_decay


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def get_device(name: str) -> torch.device:
    """Device for a CLI name: "cuda", "cpu", or "tpu" (Cloud TPU through TorchTPU)."""
    if name.startswith("tpu"):
        with contextlib.suppress(ImportError):
            import torch_tpu  # noqa: F401  # registers "tpu" when torch did not autoload it
    return torch.device(name)


def _to_cpu(x: Any) -> Any:
    if isinstance(x, Tensor):
        return x.detach().cpu()
    if isinstance(x, dict):
        return {k: _to_cpu(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_to_cpu(v) for v in x)
    return x


def save_checkpoint(path: str | Path, model: ChessNet, **extra: Any) -> None:
    """Tensors are saved on the CPU, so a checkpoint from a TPU loads on a GPU box and back."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k.removeprefix("_orig_mod."): v for k, v in model.state_dict().items()}
    tmp = path.with_suffix(".tmp")
    torch.save(_to_cpu({"config": asdict(model.cfg), "model": state, **extra}), tmp)
    tmp.replace(path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[ChessNet, dict[str, Any]]:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = dict(ck["config"])
    if "geo_gate" in cfg:  # v1 (geometry bias, no smolgen)
        cfg.pop("geo_gate")
        cfg.update(smolgen=False, geo=True)
    model = ChessNet(ModelConfig(**cfg)).to(device)
    model.load_state_dict(ck["model"])
    return model, ck
