# Pop!_OS 24.04 LTS (ThinkPad) — Step-by-Step Runbook from First Principles

This guide walks you through running the entire **AC-OPF** and **AC-PF** pipeline **100% offline** on your **ThinkPad (AMD Ryzen 5 PRO 215, 6 Zen 4 cores / 12 threads, 14.25 GiB RAM, Pop!_OS 24.04 LTS)**, assuming your repository lives in `~/Documents/`.

Every command below is listed **one at a time**, with a first-principles explanation of what it does and why.

---

## Part 0: Pop!_OS Terminal Basics (How to Open Multiple Terminals)

Before running commands, know these 3 shortcuts on Pop!_OS:
- **Open a new terminal window:** `Super + T` (Windows key + `T`)
- **Open a new tab inside the same terminal:** `Ctrl + Shift + T`
- **Switch between tabs:** `Alt + 1`, `Alt + 2`, `Alt + 3` (or click the tab)
- **Stop a running command safely:** `Ctrl + C`

> **For long overnight runs, use `tmux`:** A `tmux` session keeps running in the background even if you accidentally close the terminal window.

---

## Part 1: One-Time Setup on Pop!_OS (Inside `~/Documents`)

### 1.1 Install required Linux tools
Installs `git` (for GitHub), `python3-venv` & `python3-pip` (isolated Python environment), `tmux` (persistent background terminal), and `htop` (live CPU & RAM monitor).

```bash
sudo apt update && sudo apt install -y git python3-venv python3-pip tmux htop zip
```

### 1.2 Go to your `Documents` folder
Moves your terminal into `~/Documents`.

```bash
cd ~/Documents
```

### 1.3 Clone the repository (skip if you already cloned it!)
Downloads the entire `main` branch (with all optimal 60k-step ThinkPad settings already configured).

```bash
git clone https://github.com/MajidMalori/Optimal-Power-Flow-Prediction-Using-Physics-Informed-Spatiotemporal-Graph-Neural-Network-.git
```

### 1.4 Enter the repository folder
Moves into the project root. Every pipeline command must be run from this folder.

```bash
cd ~/Documents/Optimal-Power-Flow-Prediction-Using-Physics-Informed-Spatiotemporal-Graph-Neural-Network-
```

### 1.5 Pull latest updates (if you already cloned earlier)
Fetches the latest commits from `origin/main` (including this runbook and all tuned configs).

```bash
git pull origin main
```

### 1.6 Create & activate your Python environment (Choose Option A or Option B)

#### Option A: Using `pyenv` + `pyenv-virtualenv` (pins exact Python 3.12.3 & auto-activates)
If `pyenv` is not installed yet on Pop!_OS, install its build dependencies and `pyenv` first:

```bash
sudo apt update && sudo apt install -y curl build-essential libssl-dev zlib1g-dev libbz2-dev libreadline-dev libsqlite3-dev libncursesw5-dev xz-utils tk-dev libxml2-dev libxmlsec1-dev libffi-dev liblzma-dev
```

```bash
curl https://pyenv.run | bash
```

Add `pyenv` to `~/.bashrc` and reload it:

```bash
echo 'export PYENV_ROOT="$HOME/.pyenv"' >> ~/.bashrc
echo '[[ -d $PYENV_ROOT/bin ]] && export PATH="$PYENV_ROOT/bin:$PATH"' >> ~/.bashrc
echo 'eval "$(pyenv init - bash)"' >> ~/.bashrc
echo 'eval "$(pyenv virtualenv-init -)"' >> ~/.bashrc
source ~/.bashrc
```

Verify `pyenv` is ready:

```bash
pyenv --version
```

If you previously created `.venv`, remove it first:

```bash
deactivate 2>/dev/null || true
rm -rf .venv
```

Install Python 3.12.3 and create a dedicated virtualenv for this repo:

```bash
pyenv install 3.12.3
```

```bash
pyenv virtualenv 3.12.3 opf-gnn
```

```bash
pyenv local opf-gnn
```

*(Because of `pyenv local opf-gnn`, the `opf-gnn` environment activates automatically every time you `cd` into this repo — no need to run `source .venv/bin/activate`!)*

#### Option B: Standard built-in `.venv` (Pop!_OS 24.04 ships with Python 3.12)
Creates `.venv/` inside the repo and activates it (run `source .venv/bin/activate` in each new terminal tab):

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 1.8 Upgrade `pip`
Ensures `pip` installs prebuilt binary wheels cleanly instead of compiling from source.

```bash
pip install --upgrade pip
```

### 1.9 Install all CPU dependencies
Installs PyTorch (CPU with Zen 4 AVX-512 acceleration), PyTorch Geometric, PyTorch Lightning, `pandapower`, `scipy`, `matplotlib`, `seaborn`, and `wandb`.

```bash
pip install -r requirements-cpu.txt
```

### 1.10 Run a 15-second sanity test
Verifies that all 9 neural network presets and `GridModel` import and execute cleanly on your ThinkPad.

```bash
pytest tests/test_models.py -q
```

---

## Part 2: Prepare for Long Runs (Prevent Sleep & Set Offline Mode)

### 2.1 Keep Pop!_OS awake while plugged in
Open **Pop!_OS Settings → Power → Automatic Suspend → Off (Plugged In)**, and keep your ThinkPad charger connected.

### 2.2 Start a persistent `tmux` session (recommended)
Creates a named session called `mlrun`. If you close the window, your job keeps running.

```bash
tmux new -s mlrun
```

*(To leave `tmux` running in the background: press `Ctrl + B`, release, then press `D`. To come back later: run `tmux attach -t mlrun`.)*

### 2.3 Set environment variables inside your terminal
Moves into the repo (auto-activates `opf-gnn` if using `pyenv`, or activates `.venv` if present), keeps W&B 100% offline (zero internet needed), and defines the 9-model list.

```bash
cd ~/Documents/Optimal-Power-Flow-Prediction-Using-Physics-Informed-Spatiotemporal-Graph-Neural-Network-
[ -f .venv/bin/activate ] && source .venv/bin/activate
export WANDB_MODE=offline
export WANDB_SILENT=true
export MODELS="StandardGCN,DynamicGCN,PIGCN,PIGCLSTM,PIGCGRU,PIResnetGCLSTM,PIResnetGCGRU,MLP,PIMLP"
```

---

## Part 3: Step-by-Step Pipeline from First Principles (Sequential Mode)

**Sequential mode** runs one case and one stage at a time. It uses the least RAM (very safe on 14.25 GiB) and lets you watch every single step finish cleanly.

Below uses `TASK=opf` and `SAMPLES=10000` (6 fractions × 10,000 steps = **60,000 samples/case**). To run **AC-PF** afterward, simply change `TASK=pf`! *(Tip: to test the full flow fast first, try `SAMPLES=720` or `SAMPLES=2880`.)*

```bash
export TASK=opf
export SAMPLES=10000
export EPOCHS=25
```

### Step 1: Data Generation (Physics Labeling)
**First principles:** Builds hourly load curves, stochastic Markov solar/wind weather profiles, and 10% topology line-switching events (`data/scenarios/`), then solves exact AC-OPF (`PIPS`) or AC-PF (`Newton-Raphson`) for every timestep across all 6 renewable fractions (`0%, 20%, 40%, 60%, 80%, 100%`) and generates the 4 raw data quality plots per case.

Run one case at a time:

```bash
python scripts/generate_data.py --task $TASK --case 33 --timesteps $SAMPLES
```
```bash
python scripts/generate_data.py --task $TASK --case 57 --timesteps $SAMPLES
```
```bash
python scripts/generate_data.py --task $TASK --case 118 --timesteps $SAMPLES
```

### Step 2: Preprocessing (Normalization, Graph Tensors & Chronological Splits)
**First principles:** Converts raw MW/MVar values to per-unit (`S_base`), builds the 20-dimensional bus feature vectors (masking PMU/slack/dispatch in OPF mode to prevent leakage), extracts exact $\pi$-model branch admittances (`branch_y_topologies.pt`), splits chronologically (**70% train / 15% val / 15% test** per renewable fraction), and generates the 4 preprocessing plots per case.

```bash
python scripts/preprocess_data.py --task $TASK --case 33
```
```bash
python scripts/preprocess_data.py --task $TASK --case 57
```
```bash
python scripts/preprocess_data.py --task $TASK --case 118
```

### Step 3: Model Training (All 9 Architectures)
**First principles:** Trains all 9 models (`StandardGCN`, `DynamicGCN`, `PIGCN`, `PIGCLSTM`, `PIGCGRU`, `PIResnetGCLSTM`, `PIResnetGCGRU`, `MLP`, `PIMLP`) using your tuned `configs/training.yaml` (`batch_size=128`, `num_workers=0`, `lr=0.0015`, `physics_warmup_epochs=3`, `max_epochs=25`, `early_stopping.patience=6`, selecting checkpoints fairly on `val_data_loss`).

```bash
python scripts/train.py --task $TASK --case 33 --epochs $EPOCHS --models "$MODELS" --offline
```
```bash
python scripts/train.py --task $TASK --case 57 --epochs $EPOCHS --models "$MODELS" --offline
```
```bash
python scripts/train.py --task $TASK --case 118 --epochs $EPOCHS --models "$MODELS" --offline
```

### Step 4: Evaluation Benchmarks (Accuracy, Physics Gap & Classical Solvers)
**First principles:** Evaluates all 9 trained models on the held-out test set for Voltage Magnitude MAE, Voltage Angle MAE, OPF Dispatch (`Pg/Qg`) MAE, 4-constraint Physics Gap (P, Q, V, Branch thermal), and speed vs. classical solvers (NR, NR+Iwamoto, Gauss-Seidel, BFS).

```bash
python scripts/evaluate.py --task $TASK --case 33 --model "$MODELS"
```
```bash
python scripts/evaluate.py --task $TASK --case 57 --model "$MODELS"
```
```bash
python scripts/evaluate.py --task $TASK --case 118 --model "$MODELS"
```

### Step 5: Predictive Uncertainty Analysis (Test-Time Augmentation)
**First principles:** Injects 5% proportional Gaussian noise into load & renewable inputs across 5 TTA forward passes to quantify spatial (per-bus) and temporal (24-hour) model doubt across all 6 renewable fractions.

```bash
python scripts/analyze_uncertainty.py --task $TASK --case 33 --model "$MODELS"
```
```bash
python scripts/analyze_uncertainty.py --task $TASK --case 57 --model "$MODELS"
```
```bash
python scripts/analyze_uncertainty.py --task $TASK --case 118 --model "$MODELS"
```

### Step 6: Solver-in-the-Loop Warm-Start & Predict-then-Repair
**First principles:** Rebuilds 60 evenly spaced test scenarios (10 per renewable fraction), verifies each matches its ground-truth label, then benchmarks classical starts (`flat`, `dc`/`pf`, `dcopf`) vs. neural interiorized warm-starts (`learned`) and fast NR projection (`repair`), reporting convergence, iterations (±95% CI), paired Wilcoxon p-values, speedup, and pre- vs. post-solve voltage CSR.

*(Use `--trials 1` for OPF and `--trials 3` for PF.)*

```bash
python scripts/benchmark_warmstart.py --task $TASK --case 33 --models "$MODELS" --samples 60 --trials 1
```
```bash
python scripts/benchmark_warmstart.py --task $TASK --case 57 --models "$MODELS" --samples 60 --trials 1
```
```bash
python scripts/benchmark_warmstart.py --task $TASK --case 118 --models "$MODELS" --samples 60 --trials 1
```

### Step 7: Systematic Component Ablation (Multi-Seed)
**First principles:** Tests `full` `PIResnetGCGRU` against 4 single-component removals (`no_physics`, `no_recurrent`, `no_residual`, `static_graph`) across 3 seeds (`0,1,2`) with warm-start evaluation, yielding 95% CIs and statistical significance flags.

```bash
python scripts/run_ablation.py --task $TASK --case 33 --seeds 0,1,2 --epochs 15 --warmstart --ws-samples 30
```
```bash
python scripts/run_ablation.py --task $TASK --case 57 --seeds 0,1,2 --epochs 15 --warmstart --ws-samples 30
```
```bash
python scripts/run_ablation.py --task $TASK --case 118 --seeds 0,1,2 --epochs 15 --warmstart --ws-samples 30
```

### Step 8: Renewable Variability & Extreme-Load Stress Test
**First principles:** Evaluates all 9 trained models under 4 operational stress regimes (`nominal`, `ramp_drop`, `forecast_error`, `extreme_load`) to verify robustness under sudden weather/load shocks.

```bash
python scripts/benchmark_stress.py --task $TASK --case 33 --models "$MODELS"
```
```bash
python scripts/benchmark_stress.py --task $TASK --case 57 --models "$MODELS"
```
```bash
python scripts/benchmark_stress.py --task $TASK --case 118 --models "$MODELS"
```

### Step 9: Defense Figures & Dedicated Cost Charts
**First principles:** Generates all 7 publication-grade defense figures (`reports/<task>/defense_figures/<case>/`) **plus** the 3 dedicated computational cost charts (`upfront_cost_breakdown.png`, `per_solve_time_comparison.png`, `cost_breakeven.png`) inside `reports/<task>/cost/<case>/`.

```bash
rm -rf reports/$TASK/cost/case33 && python scripts/plot_opf_defense.py --task $TASK --case 33
```
```bash
rm -rf reports/$TASK/cost/case57 && python scripts/plot_opf_defense.py --task $TASK --case 57
```
```bash
rm -rf reports/$TASK/cost/case118 && python scripts/plot_opf_defense.py --task $TASK --case 118
```

### Step 10: Package All Graphs & Tables Into a Zip
Creates a single shareable `.zip` (automatically ignored by Git) containing all generated figures and CSVs.

```bash
zip -r ${TASK^^}_60k_Defense_Graphs_and_Tables.zip reports/$TASK/
```

---

## Part 4: Running in Parallel Mode (Faster Multi-Core Execution)

Your Ryzen 5 PRO 215 has **6 full Zen 4 cores / 12 threads**, so running `case33`, `case57`, and `case118` in parallel cuts total wall-clock time by **~2×–2.5×**.

### Option A: One-Command Parallel Pipeline (`run_pipeline.sh`)
`run_pipeline.sh` automatically launches all 3 cases (`33`, `57`, `118`) in parallel background processes with `OMP_NUM_THREADS=4` and logs each step cleanly under `logs/pipeline_logs/`.

**Run full OPF (all 3 cases in parallel, preventing sleep):**

```bash
systemd-inhibit --what=idle:sleep bash -c 'TASK=opf SAMPLES=10000 EPOCHS=25 bash run_pipeline.sh'
```

**When OPF finishes, run full PF (reuses the exact same cached scenarios!):**

```bash
systemd-inhibit --what=idle:sleep bash -c 'TASK=pf SAMPLES=10000 EPOCHS=25 bash run_pipeline.sh'
```

### Option B: Manual 3-Tab Parallel Execution (Visual & Easy to Control)
If you prefer watching each grid live instead of background logs:
1. Open **3 terminal tabs** (`Ctrl + Shift + T` twice).
2. In **every tab**, run:
   ```bash
   cd ~/Documents/Optimal-Power-Flow-Prediction-Using-Physics-Informed-Spatiotemporal-Graph-Neural-Network-
   source .venv/bin/activate
   export OMP_NUM_THREADS=4 WANDB_MODE=offline WANDB_SILENT=true
   ```
3. Run **`--case 33`** commands in **Tab 1**, **`--case 57`** commands in **Tab 2**, and **`--case 118`** commands in **Tab 3**!

---

## Part 5: Monitoring Progress & RAM Safety (14.25 GiB ThinkPad)

### Watch live progress logs (in a new tab: `Ctrl + Shift + T`)

```bash
tail -f logs/pipeline_logs/opf/case33/case33_generation.txt
```

```bash
tail -f logs/pipeline_logs/opf/case33/case33_training.txt
```

### Watch live CPU & RAM usage

```bash
htop
```

> **14.25 GiB RAM tip:** During **Step 1 (Data Generation)**, all 3 cases run easily in parallel (~1–2 GiB total). During **Step 3 (Training at 60,000 samples)**, if `htop` shows RAM climbing above **12 GiB** while all 3 cases train simultaneously, run `case33` + `case57` in parallel first and then run `case118` sequentially by itself — zero risk of hitting swap or OOM.

---

## Part 6: Ready-to-Paste Blocks for Your 3 `tmux` Sessions (`mlrun`, `mlrun2`, `mlrun3`)

These 3 blocks are completely self-contained (preprocess → train all 9 models → evaluate → uncertainty → warm-start → 3-seed ablation → stress test → defense & cost plots). Just `tmux attach` to each session and paste its block!

### Sanity Check First (confirm all 18 raw audit files exist)

```bash
ls data/raw/opf/case33/*audit*.json data/raw/opf/case57/*audit*.json data/raw/opf/case118/*audit*.json | wc -l
```

---

### Terminal 1 — `mlrun` (`case33` OPF)

```bash
cd ~/Documents/Optimal-Power-Flow-Prediction-Using-Physics-Informed-Spatiotemporal-Graph-Neural-Network-
[ -f .venv/bin/activate ] && source .venv/bin/activate
export TASK=opf CASE=33 EPOCHS=25 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_MODE=offline WANDB_SILENT=true
export MODELS="StandardGCN,DynamicGCN,PIGCN,PIGCLSTM,PIGCGRU,PIResnetGCLSTM,PIResnetGCGRU,MLP,PIMLP"

systemd-inhibit --what=idle:sleep bash -c '
python scripts/preprocess_data.py --task $TASK --case $CASE &&
python scripts/train.py --task $TASK --case $CASE --epochs $EPOCHS --models "$MODELS" --offline &&
python scripts/evaluate.py --task $TASK --case $CASE --model "$MODELS" &&
python scripts/analyze_uncertainty.py --task $TASK --case $CASE --model "$MODELS" &&
python scripts/benchmark_warmstart.py --task $TASK --case $CASE --models "$MODELS" --samples 60 --trials 1 &&
python scripts/run_ablation.py --task $TASK --case $CASE --seeds 0,1,2 --epochs 15 --warmstart --ws-samples 30 &&
python scripts/benchmark_stress.py --task $TASK --case $CASE --models "$MODELS" &&
rm -rf reports/$TASK/cost/case$CASE &&
python scripts/plot_opf_defense.py --task $TASK --case $CASE &&
echo "=== CASE 33 OPF COMPLETE ==="
'
```

---

### Terminal 2 — `mlrun2` (`case57` OPF)

```bash
cd ~/Documents/Optimal-Power-Flow-Prediction-Using-Physics-Informed-Spatiotemporal-Graph-Neural-Network-
[ -f .venv/bin/activate ] && source .venv/bin/activate
export TASK=opf CASE=57 EPOCHS=25 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_MODE=offline WANDB_SILENT=true
export MODELS="StandardGCN,DynamicGCN,PIGCN,PIGCLSTM,PIGCGRU,PIResnetGCLSTM,PIResnetGCGRU,MLP,PIMLP"

systemd-inhibit --what=idle:sleep bash -c '
python scripts/preprocess_data.py --task $TASK --case $CASE &&
python scripts/train.py --task $TASK --case $CASE --epochs $EPOCHS --models "$MODELS" --offline &&
python scripts/evaluate.py --task $TASK --case $CASE --model "$MODELS" &&
python scripts/analyze_uncertainty.py --task $TASK --case $CASE --model "$MODELS" &&
python scripts/benchmark_warmstart.py --task $TASK --case $CASE --models "$MODELS" --samples 60 --trials 1 &&
python scripts/run_ablation.py --task $TASK --case $CASE --seeds 0,1,2 --epochs 15 --warmstart --ws-samples 30 &&
python scripts/benchmark_stress.py --task $TASK --case $CASE --models "$MODELS" &&
rm -rf reports/$TASK/cost/case$CASE &&
python scripts/plot_opf_defense.py --task $TASK --case $CASE &&
echo "=== CASE 57 OPF COMPLETE ==="
'
```

---

### Terminal 3 — `mlrun3` (`case118` OPF)

```bash
cd ~/Documents/Optimal-Power-Flow-Prediction-Using-Physics-Informed-Spatiotemporal-Graph-Neural-Network-
[ -f .venv/bin/activate ] && source .venv/bin/activate
export TASK=opf CASE=118 EPOCHS=25 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 WANDB_MODE=offline WANDB_SILENT=true
export MODELS="StandardGCN,DynamicGCN,PIGCN,PIGCLSTM,PIGCGRU,PIResnetGCLSTM,PIResnetGCGRU,MLP,PIMLP"

systemd-inhibit --what=idle:sleep bash -c '
python scripts/preprocess_data.py --task $TASK --case $CASE &&
python scripts/train.py --task $TASK --case $CASE --epochs $EPOCHS --models "$MODELS" --offline &&
python scripts/evaluate.py --task $TASK --case $CASE --model "$MODELS" &&
python scripts/analyze_uncertainty.py --task $TASK --case $CASE --model "$MODELS" &&
python scripts/benchmark_warmstart.py --task $TASK --case $CASE --models "$MODELS" --samples 60 --trials 1 &&
python scripts/run_ablation.py --task $TASK --case $CASE --seeds 0,1,2 --epochs 15 --warmstart --ws-samples 30 &&
python scripts/benchmark_stress.py --task $TASK --case $CASE --models "$MODELS" &&
rm -rf reports/$TASK/cost/case$CASE &&
python scripts/plot_opf_defense.py --task $TASK --case $CASE &&
echo "=== CASE 118 OPF COMPLETE ==="
'
```

---

### After All 3 Finish: Zip All OPF Graphs & Tables

```bash
cd ~/Documents/Optimal-Power-Flow-Prediction-Using-Physics-Informed-Spatiotemporal-Graph-Neural-Network-
zip -r OPF_60k_Defense_Graphs_and_Tables.zip reports/opf/
ls -lh OPF_60k_Defense_Graphs_and_Tables.zip
```

*(When you're ready to run **PF** later on the exact same cached scenarios, just change `TASK=opf` → `TASK=pf` and `--trials 1` → `--trials 3`, and run `python scripts/generate_data.py --task pf --case $CASE --timesteps 10000` before `preprocess_data.py`!)*
