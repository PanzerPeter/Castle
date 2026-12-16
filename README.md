# CASTLE

**C**ouncil of **A**nalyst heads on a **S**quare-token **T**ransformer with **L**ayered residuals and **E**xploration

CASTLE is a chess engine built around one deep, narrow transformer that reads the board as 64 square tokens. Several analyst heads share the trunk and each predicts something different about the position. Batched PUCT MCTS picks the moves. Training starts supervised on Stockfish-annotated Lichess positions and continues with self-play reinforcement learning.

| Letter | Part | Where |
|---|---|---|
| Council of Analyst heads | policy, WDL, search value, moves-left, opponent reply, threat map, optional VQ plan codebook | `model.py` |
| Square-token Transformer | 64 square tokens plus one global feature token, 18 layers, d=288, 9 heads, smolgen attention bias, 24.2M parameters | `encode.py`, `model.py` |
| Layered residuals | Block Attention Residuals instead of plain PreNorm sums | `model.py` |
| Exploration | batched PUCT MCTS (tree, move generation and features in Rust) with an adaptive search budget, playout-cap randomisation in self-play | `search.py`, `rust/`, `selfplay.py` |

[COMMANDS.md](COMMANDS.md) lists the full pipeline, from download to play, with default arguments.

## Results

The v2 supervised model (`castle-v2.pt`, 150k steps, 154M positions, about 20 h on an RTX 5070) played Stockfish 19 at `UCI_Elo 3190`, the strongest level Stockfish allows when its strength is limited, and full-strength stash-bot as a second anchor at 3130. Each match was 350 games, and each opening was played once with each colour. CASTLE searched 400 playouts per move and the opponents got 2 s per move:

```
$ uv run castle-match ladder checkpoints/castle-v2.pt --elos 3190 \
    --anchor tools/stash/src/stash-bot=3130 --movetime 2 --games 350

  vs Stockfish 3190    177.5/350 (50.7 %) -> 3195 +/- 36
  vs stash-bot (3130)  256.5/350 (73.3 %) -> 3305 +/- 41
  pooled Elo           3246 (95 % 3220..3272)
```

| Model | Pooled Elo | 95 % interval |
|---|---|---|
| v2 supervised | 3246 | 3220..3272 |
| v1 supervised | 3196 | 3172..3219 |

Stockfish calibrates `UCI_Elo` at 120 s + 1 s, about 2 to 3 s per move, so the Stockfish number is close to its own scale. The stash-bot anchor uses that engine's published rating. Neither is a FIDE rating.

RL-tuned v2 models will follow.

## Quick start: play against it

Works the same on Linux and Windows. Trained your own instead? Pass its `.pt` file to `--ckpt`. The model weights are a release asset, not part of the repo.

1. Install the tools once:
   - [uv](https://docs.astral.sh/uv/): `curl -LsSf https://astral.sh/uv/install.sh | sh` (Linux) or `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"` (Windows)
   - [Rust](https://rustup.rs) (on Windows, rustup also asks you to install the Visual Studio C++ Build Tools: accept)
   - Git
2. Get the code and build it (uv downloads Python 3.12 and PyTorch, and compiles the Rust core):

   ```bash
   git clone https://github.com/PanzerPeter/Castle.git castle
   cd castle
   uv sync
   ```

3. Download the weights (`castle-v2.pt`, about 97 MB) from the [latest release](https://github.com/PanzerPeter/Castle/releases/latest), or from the terminal (use `curl.exe` in Windows PowerShell, where `curl` is an alias):

   ```bash
   mkdir checkpoints
   curl -L -o checkpoints/castle-v2.pt https://github.com/PanzerPeter/Castle/releases/latest/download/castle-v2.pt
   ```

4. Start the web UI and open http://127.0.0.1:8000 in your browser:

   ```bash
   uv run castle-web --ckpt checkpoints/castle-v2.pt
   ```

   No NVIDIA GPU? Add `--device cpu`. It works but searches far fewer playouts per second.

### Windows without build tools

Each release ships a prebuilt Windows wheel, so this route needs neither Rust, Visual Studio nor Git. It installs the CPU build of PyTorch (about 110 MB instead of several GB). Install [uv](https://docs.astral.sh/uv/), then in PowerShell:

```powershell
curl.exe -L -o castle-v2.pt https://github.com/PanzerPeter/Castle/releases/latest/download/castle-v2.pt
uvx --from https://github.com/PanzerPeter/Castle/releases/latest/download/castle-2.0.0-cp312-abi3-win_amd64.whl castle-web --ckpt castle-v2.pt
```

Then open http://127.0.0.1:8000. The device is picked automatically (CUDA if available, else CPU).

Use forward slashes in paths on both systems, or quote Windows paths (`"C:\chess\latest.pt"`). To use a chess GUI (Cute Chess, Arena, BanksiaGUI) instead, point it at the UCI engine: `.venv/bin/castle-uci` on Linux, `.venv\Scripts\castle-uci.exe` on Windows, with the argument `--ckpt <absolute path to the .pt file>`. See [Playing](#playing) for options.

## Setup

Needs Python 3.12, an NVIDIA GPU (cu128 wheels cover Blackwell/sm_120), [uv](https://docs.astral.sh/uv/) and a Rust toolchain ([rustup](https://rustup.rs)). The search tree, move generation and feature encoder are a Rust extension (`castle._core`, built with maturin).

```bash
git clone https://github.com/PanzerPeter/Castle.git castle && cd castle
uv sync    # also compiles rust/ in release mode; reruns when rust/src changes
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
uv run castle-prep    # data/lichess_db_eval.jsonl.zst -> data/evals, 50 % sample, about 190M positions
```

`--sample 0.5` takes a uniform 50 % of the whole file (about 40 GB of shards), so a training run sees each position about once, which avoids any ordering bias in the dump. The output is about 220 bytes per position in shards of 1M. Features and labels are built on the fly by DataLoader workers, so encoder changes never need a re-prep. The last shard is held out for validation.

## Training

```bash
# 1. measure throughput on this machine (eager vs compiled)
uv run castle-bench --no-compile
uv run castle-bench

# 2. supervised training
uv run castle-train    # data/evals -> checkpoints/v2/sup, 150k steps of 1024 (154M positions), compiled

# quicker baseline first: half the depth
uv run castle-train --out checkpoints/v2/sup12 --layers 12 --steps 100000
```

Training uses Muon on the transformer matrices and AdamW elsewhere, bf16 autocast, and a warmup-stable-decay schedule. Activation checkpointing is on by default (`--no-grad-ckpt` turns it off): batch 512 needs it to fit in 12 GB (4.8 GB peak with it, out of memory without). torch.compile roughly doubles activation memory compared with eager, so a compiled batch of 1024 would need about 15 GB. The default batch of 1024 therefore runs as two accumulated micro-batches of 512 (`--accum 2`).

Metrics go to stdout and to `<out>/metrics.jsonl`. Checkpoints:
- `latest.pt`: model plus optimizer, for `--resume`
- `model_<step>.pt`: model only

### Ablations

Each flag changes one design choice. Compare validation `policy_top1` and `wdl`, then Elo.

```bash
--residual prenorm        # standard residuals instead of Attention Residuals
--attnres-block 1         # Full AttnRes instead of Block AttnRes
--ffn swiglu              # SwiGLU instead of ReLU^2
--no-smolgen              # no position-dependent attention bias
--w-opp 0 --w-threat 0    # drop the auxiliary heads
```

### Plan codebook (phase 3)

Fine-tune a supervised checkpoint with the VQ plan module. Repeat the base model's flags if they differed from the defaults:

```bash
uv run castle-train --init checkpoints/v2/sup/latest.pt --plan-codes 512 \
    --out checkpoints/v2/plan --steps 50000
```

At play time, set the `PlanK` UCI option (for example 4). The root priors then mix in the best move of each of the k most likely plans. Keep it only if it beats `PlanK 0` in an arena match.

## Strength

```bash
# vs Stockfish UCI_Elo levels (1320..3190), pooled Elo estimate
uv run castle-match ladder checkpoints/v2/sup/latest.pt --stockfish <path from find> \
    --elos 2200 2500 2800 3190 --games 40 --playouts 400 --pgn ladder.pgn

# checkpoint vs checkpoint
uv run castle-match arena checkpoints/a.pt checkpoints/b.pt --games 100 --playouts 200

# no checkpoints given: v2 supervised (checkpoints/v2/sup_250k.pt) vs v1 (checkpoints/v1/sup_200k.pt)
uv run castle-match arena --games 100
```

Checkpoints live in `checkpoints/v<N>/`, one folder per architecture generation (`VERSION` in `model.py`, currently 2). Bump it on an incompatible architecture change so new runs land in a fresh folder. v1 checkpoints (geometry attention bias, before smolgen) still load, so old generations stay playable in the arena. Every match shows one progress bar with the running score.

Every opening is played twice with colours swapped, and games run in `--workers` processes. Both commands print the average playouts per move. `--adaptive` turns on the adaptive search budget (see [Search budget](#search-budget)) with `--playouts` as the base, `--min-playouts` (150) as the floor and `--max-playouts` (3000) as the cap. Compare adaptive and fixed settings at equal average playouts.

### Policy temperature sweep

Run this on every new supervised model before RL. It plays each policy softmax temperature against 1.0 with the same checkpoint and a fixed budget, and recommends the best one if its gain is significant at 95 %. Leela searches at 1.359 by default.

```bash
uv run castle-match sweep checkpoints/v2/sup/latest.pt --temps 1.2 1.4 1.6 --games 200 --playouts 400
```

Use the result as the UCI `PolicyTemp` and `--policy-temp` in matches, and as the `SearchConfig.policy_temp` default in `search.py`.

## Reinforcement learning

```bash
uv run castle-selfplay loop --watch    # starts from checkpoints/v2/sup/latest.pt, works in rl/
```

Each generation runs three steps, and `rl/state.json` records the history:
1. Self-play with the current best network, writing to `rl/buffer`. Playout-cap randomisation and Dirichlet noise are on, and resignation is checked against 10 % of games played out.
2. Training on the newest `--window` self-play positions, mixed with supervised batches. The step count is set so each new position is trained on `--reuse` times on average (default 2). The share of self-play batches rises from `--mix 0.5` to `--mix-final 0.8` over `--mix-gens 10` generations. The learning rate is a flat 5e-5 after a 200-step warmup (`--warmup`): 2e-4 without warmup knocked the supervised net out of its minimum, and 2e-5 barely moved it. The value target is `0.2 x search value + 0.8 x game result` (`--q-ratio`, Leela's q_ratio), which cuts the noise of results when most games are draws.
3. A gating match against the best network, printed with an Elo estimate and its 95 % interval. The candidate is promoted unless the whole interval is below 0 Elo, so the gate only stops clear regressions. The old "55 % or more" rule needed about +35 Elo per generation and promoted nothing in 13 generations. `--gate-games 0` skips the gate. Training continues from the candidate either way (AlphaGo Zero style).

Self-play is limited by GPU compute. The network evaluates about 5k positions/s in eager bf16. The Rust tree runs about 330k nodes/s per process without the network (the old Python tree ran 4k), so CPU time per playout is no longer a factor. Full searches always spend their whole budget, so every recorded target has the same quality. Fast searches after the sampling plies stop once no other move can overtake the best one, which saves playouts without changing the move. The training phase compiles by default (`--no-compile` turns it off), which makes its steps 2.9x faster.

Start a new `--work` directory (or move the old `rl/` away) when the architecture changes: old checkpoints and `state.json` do not carry over.

You can stop it with Ctrl+C at any point. Self-play chunks, `train/latest.pt`, `best.pt` and `state.json` are all written atomically. Rerunning the same command resumes at the current generation. If self-play for that generation had finished, it goes straight to training. Training resumes from its last checkpoint, which it saves once per generation. Unfinished games and partial training steps are lost. Rerun with `--generations` set to the number of generations you want left.

Add `--watch` (or `--watch 9000`) to `loop` or `generate` to serve a live view of every self-play board at http://127.0.0.1:8001. Boards are grouped by worker and update about 4 times a second. Use `--watch-host 0.0.0.0` to view it from another machine.

### Cloud TPU (Colab v5e-1)

`--device tpu` runs every phase on a Cloud TPU through [TorchTPU](https://github.com/google-pytorch/torch_tpu), the native PyTorch backend that replaced PyTorch/XLA. The commands are at the end of [COMMANDS.md](COMMANDS.md). What changes against the GPU setup:
- One process owns the chip, so self-play and gating need `--workers 1`. Batch more games in that process instead (`--concurrent 512`), and add `--pipeline`: the games are searched in two halves, so the TPU evaluates one half while the CPU expands the other.
- The TPU compiles one program per input shape. Search batches are padded to power-of-two sizes and the legal-move width to 256, so only about ten shapes get compiled. Each takes a few minutes the first time it appears.
- `--no-compile` for training. TorchTPU fuses ops in eager mode with `TORCH_TPU_DEFER_AND_FUSE=1`.
- Checkpoints are saved with CPU tensors, so `best.pt` from Colab loads on the GPU box and back.

## Playing

```bash
# browser UI
uv run castle-web --ckpt checkpoints/v2/sup/latest.pt          # Flask, http://127.0.0.1:8000

# UCI engine (Cute Chess, Arena, BanksiaGUI, cutechess-cli, lichess-bot)
.venv/bin/castle-uci --ckpt /abs/path/checkpoints/v2/sup/latest.pt     # Windows: .venv\Scripts\castle-uci.exe
```

UCI options:

| Option | Default | Meaning |
|---|---|---|
| `Checkpoint` | | checkpoint to load |
| `Device` | `cuda` | torch device |
| `Playouts` | 800 | base playouts when no time control is given |
| `MinPlayouts` | 150 | adaptive floor: no early stop before this |
| `MaxPlayouts` | 3000 | adaptive cap; with a clock, the hard time limit is the planned time x MaxPlayouts / Playouts |
| `LeavesPerStep` | 16 | leaves evaluated per batched step |
| `CPuct` | 1.745 | exploration constant |
| `PolicyTemp` | 1.0 | softmax temperature on the policy |
| `PlanK` | 0 | plan codes mixed into root priors (0 = off) |
| `MoveOverheadMs` | 50 | time reserved per move for overhead |
| `CacheSize` | 200000 | positions whose network outputs are kept between moves (LRU, about 100 MB), 0 = off |

It supports `go nodes`, `go movetime`, clock times, and `go infinite` with `stop`. `go nodes` and `go movetime` are exact. Clock play and plain `go` use the adaptive search budget.

### Search budget

The search decides how much to think between a floor and a cap, by rules rather than a learned controller:

- **Floor and cap.** No move stops before `MinPlayouts` (150) or passes `MaxPlayouts` (3000). A forced move is played at once.
- **Early stop: smart pruning** (Leela's rule, factor 1.33): stop when the second-best move can no longer catch the best one in the remaining budget.
- **Early stop: KLD gain** (Leela's rule): every 100 playouts, measure how much the root visit distribution changed per playout. Stop when it is below 5e-5, the threshold Leela's test80 run used.
- **Extensions.** At the planned budget the search adds half the base (up to the cap) while it is unstable: the most-visited and highest-value moves disagree (AlphaGo's rule), the best move changed within the last third of the playouts, or the root value fell by 0.1 since the previous search. Early stops do not fire while the search is unstable.

The extension constants in `search.py` are starting values. Confirm them with an arena match at equal average playouts.

Set `CASTLE_COMPILE=1` to run search inference through torch.compile with CUDA graphs, using padded batch buckets. The first moves are slow while it compiles. After that, small batches (UCI play) run much faster.

## Development

```bash
uv run pytest -q
uv run flake8 src tests
uv run mypy src
cargo clippy --manifest-path rust/Cargo.toml --release
```

## Layout

```
src/castle/
  encode.py    board -> square/global feature tokens (via the Rust core), move <-> policy index
  model.py     transformer trunk (AttnRes, smolgen), heads, VQ plan module
  data.py      Lichess eval prep, label building, supervised and self-play streams
  search.py    search loop, adaptive budget, GPU evaluator with position cache
  train.py     training loop, losses, Muon/AdamW, WSD schedule
  selfplay.py  self-play workers and the RL loop
  match.py     Stockfish ladder, arena, Elo estimates
  uci.py       UCI engine
  web.py       browser UI
  bench.py     throughput benchmark
rust/src/
  encode.rs    feature encoder (python-chess rules, ported exactly)
  tree.rs      PUCT tree: selection, virtual loss, backup, draw rules, subtree reuse
  lib.rs       PyO3 bindings: batched gather / apply, castle._core
tests/         pytest suite
```
