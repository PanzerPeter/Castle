# CASTLE

**C**ouncil of **A**nalyst heads on a **S**quare-token **T**ransformer with **L**ayered residuals and **E**xploration

CASTLE is a chess engine built around one deep, narrow transformer that reads the board as 64 square tokens. Several analyst heads share the trunk and each predicts something different about the position. Batched PUCT MCTS picks the moves. Training starts supervised on Stockfish-annotated Lichess positions and continues with self-play reinforcement learning.

I built the whole thing, from the first line of code to the result below, in one day.

| Letter | Part | Where |
|---|---|---|
| Council of Analyst heads | policy, WDL, search value, moves-left, opponent reply, threat map, optional VQ plan codebook | `model.py` |
| Square-token Transformer | 64 square tokens plus one global feature token, 24 layers, d=256, 19.5M parameters | `encode.py`, `model.py` |
| Layered residuals | Block Attention Residuals instead of plain PreNorm sums, plus a gated geometry bias | `model.py` |
| Exploration | batched PUCT MCTS with playout-cap randomisation in self-play | `search.py`, `selfplay.py` |

Design notes, rationale and measurements are in [details.md](details.md). [COMMANDS.md](COMMANDS.md) lists the full pipeline, from download to play, with default arguments.

## Results

This is the self-play RL checkpoint (`rl/best.pt`) against Stockfish 19 at `UCI_Elo 3190`, the strongest level Stockfish allows when its strength is limited, and against full-strength stash-bot as a second anchor at 3130. Each match was 400 games. Each opening was played once with each colour, CASTLE searched 400 playouts per move and the opponents got 2 s per move:

```
$ uv run castle-match ladder rl/best.pt --elos 3190 \
    --anchor tools/stash/src/stash-bot=3130 --movetime 2 --games 400

  vs Stockfish 3190    181.0/400 (45.2 %) -> 3157 +/- 34
  vs stash-bot (3130)  259.5/400 (64.9 %) -> 3237 +/- 36
  pooled Elo           3196 (95 % 3172..3219)
  wall time            3h 29m 05s
```

Stockfish calibrates `UCI_Elo` at 120 s + 1 s, about 2 to 3 s per move, so the Stockfish number is close to its own scale. The stash-bot anchor uses that engine's published rating. Neither is a FIDE rating.

## Setup

Needs Python 3.12, an NVIDIA GPU (cu128 wheels cover Blackwell/sm_120) and [uv](https://docs.astral.sh/uv/).

```bash
git clone <repo-url> castle && cd castle
uv sync
```

### Stockfish (the ladder opponent)

The Arch repos do not ship Stockfish (it is in the AUR). Use the official universal binary:

```bash
mkdir -p tools && cd tools
curl -LO https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz
tar xzf stockfish-linux-x86-64-universal.tar.gz
find "$PWD" -type f -name 'stockfish*' -perm -u+x    # prints the binary path to pass as --stockfish
cd ..
```

(`paru -S stockfish` from the AUR works too.)

### Training data

The Lichess evaluation dump has about 420M positions with Stockfish multipv evaluations. `castle-prep` streams the compressed file without unpacking it.

```bash
mkdir -p data
curl -L -o data/lichess_db_eval.jsonl.zst https://database.lichess.org/lichess_db_eval.jsonl.zst
uv run castle-prep    # data/lichess_db_eval.jsonl.zst -> data/evals, 8 % sample, 30M positions
```

`--sample 0.08` takes a uniform 8 % of the whole file, which avoids any ordering bias in the dump. The output is about 220 bytes per position in shards of 1M. Features and labels are built on the fly by DataLoader workers, so encoder changes never need a re-prep. The last shard is held out for validation.

## Training

```bash
# 1. measure throughput on this machine (eager vs compiled)
uv run castle-bench --no-compile
uv run castle-bench

# 2. supervised training
uv run castle-train    # data/evals -> checkpoints/sup, 200k steps, compiled

# quicker baseline first: half the depth
uv run castle-train --out checkpoints/sup12 --layers 12 --steps 100000
```

Training uses Muon on the transformer matrices and AdamW elsewhere, bf16 autocast, and a warmup-stable-decay schedule. Activation checkpointing is on by default (`--no-grad-ckpt` turns it off): batch 512 at 24 layers needs it to fit in 12 GB.

Metrics go to stdout and to `<out>/metrics.jsonl`. Checkpoints:
- `latest.pt`: model plus optimizer, for `--resume`
- `model_<step>.pt`: model only

### Ablations

Each flag changes one design choice. Compare validation `policy_top1` and `wdl`, then Elo.

```bash
--residual prenorm        # standard residuals instead of Attention Residuals
--attnres-block 1         # Full AttnRes instead of Block AttnRes
--ffn swiglu              # SwiGLU instead of ReLU^2
--no-geo-gate             # static geometry bias (no global-token gate)
--w-opp 0 --w-threat 0    # drop the auxiliary heads
```

### Plan codebook (phase 3)

Fine-tune a supervised checkpoint with the VQ plan module. Repeat the base model's flags if they differed from the defaults:

```bash
uv run castle-train --init checkpoints/sup/latest.pt --plan-codes 512 \
    --out checkpoints/plan --steps 50000
```

At play time, set the `PlanK` UCI option (for example 4). The root priors then mix in the best move of each of the k most likely plans. Keep it only if it beats `PlanK 0` in an arena match (see the kill condition in details.md).

## Strength

```bash
# vs Stockfish UCI_Elo levels (1320..3190), pooled Elo estimate
uv run castle-match ladder checkpoints/sup/latest.pt --stockfish <path from find> \
    --elos 2200 2500 2800 3190 --games 40 --playouts 400 --pgn ladder.pgn

# checkpoint vs checkpoint
uv run castle-match arena checkpoints/a.pt checkpoints/b.pt --games 100 --playouts 200
```

Every opening is played twice with colours swapped, and games run in `--workers` processes.

## Reinforcement learning

```bash
uv run castle-selfplay loop --watch    # starts from checkpoints/sup/latest.pt, works in rl/
```

Each generation runs three steps, and `rl/state.json` records the history:
1. Self-play with the current best network, writing to `rl/buffer`. Playout-cap randomisation and Dirichlet noise are on, and resignation is checked against 10 % of games played out.
2. Training on the newest `--window` self-play positions, mixed with supervised batches. The step count is set so each new position is trained on `--reuse` times on average (default 2). Half the batches are supervised (`--mix 0.5`), and the learning rate is a flat 2e-5, 2 % of the supervised peak: restarting near the peak undoes the annealing of the supervised run.
3. A gating match against the best network, printed with an Elo estimate and its 95 % interval. The candidate is promoted at 55 % or more. Training continues from the candidate either way (AlphaGo Zero style).

Self-play is limited by GPU compute. The network evaluates about 5.2k positions/s, and 8 workers with 64 games each reach about 5.35k playouts/s. `CASTLE_COMPILE=1` and other worker or concurrency settings measured the same or slower. The training phase compiles by default (`--no-compile` turns it off), which makes its steps 2.9x faster.

You can stop it with Ctrl+C at any point. Self-play chunks, `train/latest.pt`, `best.pt` and `state.json` are all written atomically. Rerunning the same command resumes at the current generation. If self-play for that generation had finished, it goes straight to training. Training resumes from its last checkpoint, which it saves once per generation. Unfinished games and partial training steps are lost. Rerun with `--generations` set to the number of generations you want left.

Add `--watch` (or `--watch 9000`) to `loop` or `generate` to serve a live view of every self-play board at http://127.0.0.1:8001. Boards are grouped by worker and update about 4 times a second. Use `--watch-host 0.0.0.0` to view it from another machine.

## Playing

```bash
# browser UI
uv run castle-web --ckpt checkpoints/sup/latest.pt          # Flask, http://127.0.0.1:8000

# UCI engine (Cute Chess, Arena, BanksiaGUI, cutechess-cli, lichess-bot)
.venv/bin/castle-uci --ckpt /abs/path/checkpoints/sup/latest.pt
```

UCI options:

| Option | Default | Meaning |
|---|---|---|
| `Checkpoint` | | checkpoint to load |
| `Device` | `cuda` | torch device |
| `Playouts` | 800 | playouts when no time control is given |
| `LeavesPerStep` | 16 | leaves evaluated per batched step |
| `CPuct` | 1.745 | exploration constant |
| `PolicyTemp` | 1.0 | softmax temperature on the policy |
| `PlanK` | 0 | plan codes mixed into root priors (0 = off) |
| `MoveOverheadMs` | 50 | time reserved per move for overhead |

It supports `go nodes`, `go movetime`, clock times, and `go infinite` with `stop`.

Set `CASTLE_COMPILE=1` to run search inference through torch.compile with CUDA graphs, using padded batch buckets. The first moves are slow while it compiles. After that, small batches (UCI play) run much faster.

## Development

```bash
uv run pytest -q
uv run flake8 src tests
uv run mypy src
```

## Layout

```
src/castle/
  encode.py    board -> square/global feature tokens, move <-> policy index
  model.py     transformer trunk (AttnRes, geometry bias), heads, VQ plan module
  data.py      Lichess eval prep, label building, supervised and self-play streams
  search.py    batched PUCT MCTS and the GPU evaluator
  train.py     training loop, losses, Muon/AdamW, WSD schedule
  selfplay.py  self-play workers and the RL loop
  match.py     Stockfish ladder, arena, Elo estimates
  uci.py       UCI engine
  web.py       browser UI
  bench.py     throughput benchmark
tests/         pytest suite
```
