# Commands, in order

Default arguments only. Every option is described in README.md.

# 1. Install dependencies into .venv and build the Rust core (needs a Rust toolchain: rustup.rs)
uv sync

# 2. Download Stockfish, the opponent used for Elo measurement
mkdir -p tools && cd tools
curl -LO https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz
tar xzf stockfish-linux-x86-64-universal.tar.gz
cd ..

# 3. Download the Lichess evaluation dump (about 420M annotated positions)
mkdir -p data
curl -L -o data/lichess_db_eval.jsonl.zst https://database.lichess.org/lichess_db_eval.jsonl.zst

# 4. Prepare training shards (uniform 50 % sample, about 190M positions)
uv run castle-prep

# 5. Measure training and inference throughput on this machine
uv run castle-bench

# 6. Supervised training (about 21 h on the RTX 5070)
uv run castle-train

# 7. Measure strength against Stockfish
uv run castle-match ladder checkpoints/v2/sup/latest.pt

# 7b. Policy temperature sweep on the new supervised model (apply the recommended PolicyTemp)
uv run castle-match sweep checkpoints/v2/sup/latest.pt

# 8. Keep a copy of the supervised model before RL
cp checkpoints/v2/sup/latest.pt checkpoints/v2/sup_250k.pt

# 9. Self-play RL loop (Ctrl+C is safe, rerun the same command to resume; live boards at http://127.0.0.1:8001)
uv run castle-selfplay loop --watch

# 10. Compare the RL model against the supervised one
uv run castle-match arena rl/best.pt checkpoints/v2/sup_250k.pt --games 100

# 10b. Compare the v2 supervised model against v1
uv run castle-match arena --games 100

# 11. Play the engine in the browser at http://127.0.0.1:8000
uv run castle-web --ckpt rl/best.pt

# 12. Use the engine in a UCI GUI (Cute Chess, Arena, lichess-bot)
.venv/bin/castle-uci --ckpt /abs/path/to/rl/best.pt

# 13. Self-play RL on a Colab TPU (Runtime > Change runtime type > v5e-1 TPU), one notebook cell per line.
#     Needs Python 3.12 (check with !python --version). The work folder sits on Drive so a disconnect only
#     costs the current phase: rerun the last line to resume.
from google.colab import drive; drive.mount("/content/drive")
!curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
import os; os.environ["PATH"] = "/root/.cargo/bin:" + os.environ["PATH"]
!pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu
!git clone https://github.com/PanzerPeter/Castle.git /content/Castle
%cd /content/Castle
!pip install -e .
#    Upload the supervised checkpoint to Drive first (MyDrive/castle/sup_250k.pt). To keep the supervised
#    anchor, also copy a few shards (data/evals/shard_0000[0-4].npy) to MyDrive/castle/evals and use
#    --data /content/drive/MyDrive/castle/evals instead of --data ''.
!TORCH_TPU_DEFER_AND_FUSE=1 castle-selfplay loop --device tpu --workers 1 --concurrent 512 --pipeline --no-compile --init /content/drive/MyDrive/castle/sup_250k.pt --work /content/drive/MyDrive/castle/rl --data ''
