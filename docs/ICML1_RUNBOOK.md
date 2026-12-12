# GPU server runbook

Replace `<GPU_SERVER>` with your GPU host and `<DATA_DIR>` with a large scratch directory on it.

Exact commands to train one Stage 1 / Thesis C config on a single GPU on <GPU_SERVER>, with data under `<DATA_DIR>`, and sync results back.

Laptop note (read-only diagnosis, 20 Nov 2026): in a normal WSL shell, `venv-cuda` reports `2.11.0+cu128 True`. `nvidia-smi` sees an RTX 2050 (WSL driver stack **595.71.05**, Windows driver **596.49**, CUDA **13.2**). WSL **2.6.3.0**, kernel **6.6.87.2-microsoft-standard-WSL2**. When the Cursor agent sandbox blocks GPU (`nvidia-smi`: “GPU access blocked by the operating system”, `/dev/dxg` missing), the same torch build reports `is_available False` — that is sandbox isolation, not a bad wheel.

## 0. On the laptop (before you leave)

From the machine that already has the private data files (they are gitignored under `data/`):

```bash
# confirm local CUDA outside any sandbox
cd ~/thesis_code
./venv-cuda/bin/python -c "import torch;print(torch.__version__, torch.cuda.is_available())"
# expect: 2.11.0+cu128 True

nvidia-smi
# WSL: Driver Version 596.49 (stack 595.71.05), CUDA Version 13.2

wsl.exe --version
# WSL version: 2.6.3.0 ; Kernel: 6.6.87.2-1
```

Keep `data/subset.jsonl` (~202M) and `data/true_citation_timeline.json` (~6.5M) ready to copy. Repo: `https://github.com/abdoali-zakir/thesis_code.git`, branch `thesis-c-final-train` (or the branch you intend to train).

## 1. SSH and layout on <GPU_SERVER>

```bash
ssh <you>@<GPU_SERVER>   # use your real hostname/login

mkdir -p <DATA_DIR>/{repo,data,models,logs}
cd <DATA_DIR>
```

## 2. Clone the repo

```bash
cd <DATA_DIR>
git clone git@github.com:abdoali-zakir/thesis_code.git repo
# or: git clone https://github.com/abdoali-zakir/thesis_code.git repo

cd <DATA_DIR>/repo
git fetch origin
git checkout thesis-c-final-train
git pull --ff-only origin thesis-c-final-train
```

Symlink gitignored data into the repo tree so configs that say `data/subset.jsonl` resolve:

```bash
mkdir -p <DATA_DIR>/repo/data
ln -sfn <DATA_DIR>/data/subset.jsonl <DATA_DIR>/repo/data/subset.jsonl
ln -sfn <DATA_DIR>/data/true_citation_timeline.json <DATA_DIR>/repo/data/true_citation_timeline.json
```

Optional: keep large model dirs off the home quota by linking `models` to `<DATA_DIR>`:

```bash
mkdir -p <DATA_DIR>/models/cdchgn_style
ln -sfn <DATA_DIR>/models <DATA_DIR>/repo/models
```

## 3. Copy data onto `<DATA_DIR>`

From the laptop (new terminal), after <GPU_SERVER> login works:

```bash
# from the laptop
rsync -avP ~/thesis_code/data/subset.jsonl \
  <you>@<GPU_SERVER>:<DATA_DIR>/data/subset.jsonl

rsync -avP ~/thesis_code/data/true_citation_timeline.json \
  <you>@<GPU_SERVER>:<DATA_DIR>/data/true_citation_timeline.json
```

If snapshots already exist and you want to skip rebuild cost:

```bash
rsync -avP ~/thesis_code/data/snapshots/ \
  <you>@<GPU_SERVER>:<DATA_DIR>/repo/data/snapshots/
```

On <GPU_SERVER>, confirm:

```bash
ls -lh <DATA_DIR>/data/subset.jsonl <DATA_DIR>/data/true_citation_timeline.json
ls -lh <DATA_DIR>/repo/data/subset.jsonl <DATA_DIR>/repo/data/true_citation_timeline.json
```

## 4. Create a CUDA venv on <GPU_SERVER>

Pick a free GPU first (see step 5). Use a CUDA-enabled torch wheel that matches the server’s driver (check `nvidia-smi` → CUDA Version). Example for CUDA 12.8 wheels (same family as laptop `venv-cuda`):

```bash
cd <DATA_DIR>/repo
python3 -m venv <DATA_DIR>/venv-cuda
source <DATA_DIR>/venv-cuda/bin/activate
python -m pip install -U pip wheel

# PyTorch CUDA build (adjust cu128 if the server needs another index)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# rest of project deps
pip install -r requirements.txt

# PyG CUDA wheels: match torch + CUDA (example for torch 2.x + cu128; change if versions differ)
python -c "import torch; print(torch.__version__, torch.version.cuda)"
pip install torch-geometric
# if needed for your torch build, also install pyg-lib / torch-scatter from
# https://data.pyg.org/whl/  matching the printed torch version

python -c "import torch;print(torch.__version__, torch.cuda.is_available())"
# expect: <version>+cuXXX True
```

## 5. Pick one GPU and start tmux

```bash
nvidia-smi
# note an idle GPU id, e.g. 0

tmux new -s thesis-c
cd <DATA_DIR>/repo
source <DATA_DIR>/venv-cuda/bin/activate
export CUDA_VISIBLE_DEVICES=0   # change to the free GPU id
python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
# expect: ... True 1
```

Detach with `Ctrl-b` then `d`. Reattach later with `tmux attach -t thesis-c`.

## 6. Run one config (single GPU)

Example: Track A `single_clean` (edit `--variant` for any key under `configs/cdchgn_style/stage1.yaml` → `variants`):

```bash
cd <DATA_DIR>/repo
source <DATA_DIR>/venv-cuda/bin/activate
export CUDA_VISIBLE_DEVICES=0

# Neo4j is not required; do not start it for training
mkdir -p <DATA_DIR>/logs

CUDA_VISIBLE_DEVICES=0 \
  <DATA_DIR>/venv-cuda/bin/python -u scripts/temporal/train.py \
  --variant single_clean \
  --seeds 0 1 2 3 4 \
  2>&1 | tee <DATA_DIR>/logs/single_clean_$(date +%Y%m%d_%H%M%S).log
```

Mature holdout example:

```bash
CUDA_VISIBLE_DEVICES=0 \
  <DATA_DIR>/venv-cuda/bin/python -u scripts/temporal/train.py \
  --variant single_clean_mature \
  --seeds 0 1 2 3 4 \
  2>&1 | tee <DATA_DIR>/logs/single_clean_mature_$(date +%Y%m%d_%H%M%S).log
```

Outputs land under `models/cdchgn_style/stage1_<variant>/` (`metrics.json`, `predictions_all_seeds.csv`, `runtime.json`). Jobs should stay under 24 hours (plan budget).

After the run, regenerate tracked result tables if this is a shippable stage:

```bash
<DATA_DIR>/venv-cuda/bin/python scripts/temporal/headline.py
cp docs/results/ablation.json frontend/src/ablationData.json
```

## 7. Sync results back

### Option A — git (docs / small metrics only)

Do **not** commit raw `data/` or large `models/` weights. Commit regenerated docs and any small tracked metrics:

```bash
cd <DATA_DIR>/repo
git status -sb
git add docs/results/ docs/cdchgn_plan.md frontend/src/ablationData.json
# add other small tracked files you intentionally changed
git commit -m "<GPU_SERVER>: record <variant> results"
git push origin HEAD
```

On the laptop:

```bash
cd ~/thesis_code
git pull --ff-only origin thesis-c-final-train
```

### Option B — rsync model dirs (full artifacts)

From the laptop:

```bash
mkdir -p ~/thesis_code/models/cdchgn_style
rsync -avP \
  <you>@<GPU_SERVER>:<DATA_DIR>/models/cdchgn_style/stage1_single_clean/ \
  ~/thesis_code/models/cdchgn_style/stage1_single_clean/

# logs (optional)
rsync -avP <you>@<GPU_SERVER>:<DATA_DIR>/logs/ ~/thesis_code/logs/gpu_server/
```

If you used the in-repo `models/` path instead of the `<DATA_DIR>/models` symlink:

```bash
rsync -avP \
  <you>@<GPU_SERVER>:<DATA_DIR>/repo/models/cdchgn_style/stage1_single_clean/ \
  ~/thesis_code/models/cdchgn_style/stage1_single_clean/
```

## 8. Hygiene checklist

- One training job at a time; one GPU via `CUDA_VISIBLE_DEVICES`.
- Neo4j stopped / unused while training.
- Seeds `0 1 2 3 4`; both cohorts when shipping a stage (`docs/GROUND_RULES.md`).
- After each shipped stage: headline + Amendments + commit + push.
- Prefer `<DATA_DIR>` for data, venv, models, and logs — not `$HOME`.
