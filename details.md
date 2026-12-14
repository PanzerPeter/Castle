# CASTLE: design notes

Working notes for this project. They are not a spec: settle each choice with an ablation, not an argument. Each section says where the idea lives in `src/castle/`.

## 1. The bet in one paragraph

One deep, narrow transformer over the 64 squares (the **trunk**) serves several **analyst heads**. Each head predicts something different about the position: the move, the outcome, the search value, the opponent's reply, threats, how many moves are left, and a discrete **plan code** from a VQ codebook. Engineered chess features enter the trunk as tokens instead of going to a separate tree model, so the "ensemble" lives inside one GPU forward pass. MCTS (PUCT) sits on top. Training starts supervised on Stockfish-annotated positions, then moves to self-play RL. A ladder of Stockfish bots at fixed Elo is used to measure strength, not as the main training opponent.

Borrowed parts (all published): AlphaZero-style PUCT search, square-token transformers (as in Leela's BT nets), Attention Residuals, the rotation trick, Muon, KataGo's playout-cap randomisation. New parts: feature tokens, the gated geometry bias, the plan codebook as a search prior, and how the analyst heads are combined.

## 2. Input (`encode.py`)

Everything is encoded from the side to move's perspective. When black moves, the board is mirrored and the colours swapped. Features are uint8 so DataLoader workers ship them cheaply, and the model rescales them.

**Square tokens (64).** Each square gets:
- the piece code (an embedding: empty plus 6 own plus 6 enemy)
- 15 numeric features:
  - attacker counts for each side
  - least valuable attacker for each side
  - pinned
  - hanging (attacked and undefended)
  - attacked by a lower-value piece
  - own and enemy king zone
  - passed, isolated and doubled pawn
  - en-passant target
  - number of our legal moves landing on the square
  - mobility of the piece standing there

**Global token (1), the "feature token".** 29 features:
- castling rights and en passant
- halfmove clock, repetition count, in-check
- piece counts per side and bishop pairs
- legal mobility for us and pseudo-legal mobility for the enemy
- game phase, king shelter, hanging-piece counts, open files near each king

**No history planes.** The Lichess eval dump gives FENs without game history. Repetition is covered by the repetition-count feature, which self-play and UCI fill in from the move stack.

**Cost.** About 0.2 ms per position, cross-checked against python-chess attack counts in the tests.

**Tree models.** In this design the XGBoost/LightGBM model from the original idea becomes the global token. A tree model runs on the CPU and would stall batched GPU search. The only good uses for one are as an offline probe (do the engineered features carry signal?) or as a distillation teacher.

## 3. Trunk (`model.py`)

| Choice | Default | Why |
|---|---|---|
| Width d | 256 | Narrow. 64 tokens are cheap, so spend the budget on depth. |
| Depth | 24 layers (48 sublayers), 19.5M parameters | Deep. AttnRes counters the dilution that hurts deep PreNorm stacks. |
| Residuals | Block AttnRes, 6 sublayers per block (8 blocks, as in the paper) | `--attnres-block 1` = Full AttnRes, `--residual prenorm` = baseline |
| Norm | RMSNorm pre-norm, QK-norm per head | |
| FFN | ReLU² (ratio 4) | `--ffn swiglu` (ratio 8/3) to ablate |
| Attention | 8 heads, gated geometry bias, PyTorch SDPA | |
| Position | learned per-square embedding plus the geometry bias | |

**Attention Residuals (arXiv 2603.15031).** PreNorm adds each sublayer's output to the residual stream with weight 1. The hidden-state norm grows like O(L), so later layers matter less and less. AttnRes replaces that sum with softmax attention over earlier outputs:

```
h_l = sum_i softmax_i( w_l . RMSNorm(v_i) ) * v_i
```

- One pseudo-query `w_l` per sublayer, **initialised to zero**. The first forward pass is then a uniform average, as the paper requires for stable training.
- The RMSNorm gain is folded into `w_l` (mathematically equivalent), so each source is normalised once, not once per sublayer.
- Training path: a loop that keeps references to the sources, not stacked copies. Autocast-safe elementwise logits avoid down-cast copies.
- Inference path: preallocated source buffer. Each sealed source's logits against all later queries come from one GEMM, which is the paper's two-phase idea. A test checks that it matches the training path to about 1e-6.

**Geometry bias (new).** Each head adds a learned bias indexed by the (dx, dy) offset between squares: a 15x15 table per head, zero init. Heads can then learn rook lines, diagonals and knight jumps directly. A zero-init linear gate on the global token scales each head's table per position, which gives position-dependent geometry for 8 extra numbers per layer. `--no-geo-gate` turns the gate off.

## 4. Analyst heads

| Head | Output | Target (supervised / self-play) | Used by search |
|---|---|---|---|
| Policy | 64x64 from-to logits (query-key product) plus 72 under-promotions, legal-masked in the loss | softmax over multipv expected scores / root visits | prior |
| WDL | softmax(3) | Stockfish eval converted to WDL / game result | value |
| q | softmax(3) | same as WDL / root search value | (training) |
| Moves-left | plies/100 | mate distance only / plies to game end | MLH (off until RL trains it) |
| Opponent reply | policy in the opponent's frame | PV move 2 / next game move | training |
| Threat map | 64 logits | pieces captured in the next 4 plies of the PV / game | training |
| Plan prior | K codes | the VQ code of the actual continuation | root diversity |

In supervised data WDL and q share the eval target. They diverge in RL, where WDL learns outcomes and q learns search values.

## 5. VQ plan codebook (phase 3: a research bet)

The plan codebook summarises the next 6 plies (PV or game continuation) as one of K discrete **plan codes**.

- **Plan encoder** (training only): a 2-layer transformer over [trunk global token (stop-gradient), 6 future move tokens] produces z, and VQ produces the code.
- **Decoder**: trunk square tokens plus the projected code plus a ply embedding feed a policy head per ply. Opponent plies use the mirrored frame. The loss is cross-entropy over the true moves.
- **Prior head**: predicts the code from the position alone.
- **Search use** (`SearchConfig.plan_k`, UCI `PlanK`): for each of the top-k codes, decode the best first move. The root priors then mix in those moves with weight `plan_eps`. This pushes search to explore *different ideas*, not just the policy's favourites.

**Quantiser.** It uses the rotation trick (arXiv 2410.06424): the forward pass equals the code, and the gradient to the encoder output is rotated and rescaled by sg(λR). A test checks both the forward value and the |q|/|e| gradient scaling. Two additions:
- **Cosine VQ.** Encoder outputs and codes are L2-normalised. Without this, the near-zero encoder outputs at init all snapped to one code: an observed collapse.
- **Codebook upkeep.** EMA codebook updates, plus dead-code restarts from batch samples.

**Kill condition.** Run an arena match of PlanK 4 vs PlanK 0 at equal playouts. If the gain is under about 20 Elo, drop it. A continuous VAE is not worth it, because search needs discrete things to branch on.

## 6. Losses (`train.py`, weights are CLI flags)

```
L = CE(policy_masked, soft target)            1.0
  + CE(WDL, smoothed 0.05)                    1.0
  + CE(q, smoothed 0.05)                      0.5
  + Huber(moves_left / 100)                   0.1   (only where known)
  + CE(opponent reply)                        0.25
  + BCE(threat map)                           0.25
  + z-loss logsumexp(policy)^2                1e-4
  + [plan] recon CE 0.5, commitment 0.25, prior CE 0.25
```

## 7. Optimiser

- **Muon** (`torch.optim.Muon`, `adjust_lr_fn="match_rms_adamw"`, so one learning rate works for both optimisers) on every attention and FFN weight matrix.
- **AdamW** (betas 0.9/0.95) everywhere else. Weight decay goes only on Linear weights. Embeddings, norms, biases, geometry tables and pseudo-queries get none.
- Warmup-stable-decay schedule, bf16 autocast, grad clipping at 1.0, optional `torch.compile`, activation checkpointing per sublayer (on by default).

## 8. Training pipeline

**Phase 1: supervised (`castle-prep`, `castle-train --data`).**
- **Prep.** Streams `lichess_db_eval.jsonl.zst` into record shards (FEN, up to 8 multipv moves and scores, a 12-ply PV), with uniform `--sample` subsampling. Castling written king-takes-rook is accepted. Scores are from White's point of view and get converted to the side to move.
- **On-the-fly labels.** DataLoader workers build features and labels (about 0.4 ms per sample, so 8 workers give roughly 20k positions/s). Encoder changes therefore never need a re-prep.
- **WDL model.** `W = sigmoid((cp - 80)/50)`, `L = sigmoid((-cp - 80)/50)`, configurable with `--wdl-a` / `--wdl-b`.

**Phase 2: self-play RL (`castle-selfplay loop`).**
- **Workers.** Each worker process searches 64 games together in one batched MCTS.
- **Playout caps.** A quarter of moves get a full search (400 playouts, Dirichlet noise) and are recorded. The rest get a fast search (100 playouts, no noise) and are not.
- **Forced moves.** A position with one legal move gets a single playout and is not recorded.
- **Resignation.** At a full-search root value below -0.95. 10 % of games have resignation disabled. When more than 5 % of their would-be resignations were wrong (at least 20 of them), the threshold drops by 0.02, persisted in `state.json`. Resigned and ply-capped games get no moves-left label.
- **Training and gating.** Train on the newest `--window` positions (default 300k), optionally mixed with supervised batches so the net stays anchored. Steps per generation = new positions x `--reuse` / (batch x self-play fraction), so each position is trained on about `--reuse` times over its life. Then gate the candidate against the best network (promote at 55 % or more) over 56 openings, both colours, so a 100-game gate has no repeated games.

**Opponent ladder (`castle-match ladder`).** Stockfish with `UCI_LimitStrength` and `UCI_Elo` from 1320 to 3190. Each opening is played twice with colours swapped. A pooled maximum-likelihood Elo with a 95 % interval is reported. Playing weak bots teaches a net to exploit weak bots, so self-play stays the training signal.

## 9. Interface

- **UCI** (`castle-uci`): `go nodes`/`movetime`/clocks/`infinite` and `stop`, tree reuse between moves, and `info` lines with WDL and a cp score using Leela's mapping.
- **Browser UI** (`castle-web`): Flask app (templates/play.html, static/play.*) with chessground and chess.js from a CDN.

## 10. Build order and status

| Step | Status |
|---|---|
| 1. Encoder plus tests against python-chess | done |
| 2. Trunk, heads, supervised training | done (smoke-tested on synthetic shards). Next: train on the real dump |
| 3. UCI, web UI, Stockfish ladder | done (UCI tested through python-chess's engine client) |
| 4. Batched MCTS | done (mate-in-1, visit accounting and terminal handling tested) |
| 5. Ablations | flags in place: `--residual`, `--attnres-block`, `--ffn`, `--no-geo-gate`, loss weights |
| 6. Self-play RL loop | done (one full generation smoke-tested) |
| 7. Plan codebook | done (`--plan-codes`, `PlanK`), behind its kill condition |

## 11. Measured on the RTX 5070 (eager PyTorch 2.11, no compile)

| What | Number |
|---|---|
| Training, default model, batch 512, checkpointing | about 600 positions/s, 5.4 GB peak |
| PreNorm baseline, same settings | about 900 positions/s |
| Search inference, bf16, batch 64 to 256 | about 5.1k positions/s |
| Search inference, batch 16 | about 1.7k positions/s (launch-bound) |
| Single-process self-play MCTS, 64 games | about 1.7k nodes/s |

**Where the gaps are:**
- **Training gap.** In eager mode, AttnRes's depth mixing is many small memory-bound kernels. `torch.compile` fuses them, so run `castle-bench --compile` to get this machine's real training number.
- **Small-batch inference.** Kernel launches dominate at batch 16. `CASTLE_COMPILE=1` (CUDA graphs) targets that.
- **Search.** The pure-Python tree is the next ceiling. Moving it to Rust (PyO3) is the upgrade once self-play throughput matters.
