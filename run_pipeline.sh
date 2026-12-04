#!/bin/bash

# ==============================================================================
# Full Independent Parallel Pipeline for Multi-GPU Environments
# Orchestrates 3 completely isolated pipelines (Case 33, 57, 118) simultaneously
# ==============================================================================

# Case Selection (Set to true to include in the run; overridable via env vars)
DO_CASE_33=${DO_CASE_33:-true}
DO_CASE_57=${DO_CASE_57:-true}
DO_CASE_118=${DO_CASE_118:-true}

# Configurations (can be overridden via env vars, e.g. TASK=opf bash run_pipeline.sh)
TASK=${TASK:-opf}           # pf or opf: data, checkpoints and reports go under <task>/
SAMPLES=${SAMPLES:-10000}   # 10,000 time steps per renewable fraction (60,000 total/case)
EPOCHS=${EPOCHS:-25}
MODELS=${MODELS:-"StandardGCN,DynamicGCN,PIGCN,PIGCLSTM,PIGCGRU,PIResnetGCLSTM,PIResnetGCGRU,MLP,PIMLP"}
# Keep CPU thread count balanced when running 3 cases in parallel on 6-core/12-thread CPUs
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export WANDB_SILENT=true
export WANDB_MODE=offline

# Execution Mode (default sequential for safe RAM & full CPU per case; set PARALLEL=true for concurrent runs)
PARALLEL=${PARALLEL:-false}

# Cleanup Controls (set to true via env vars or below to wipe before running)
DO_CLEAN_REPORTS=${DO_CLEAN_REPORTS:-false}         # Wipe reports/${TASK} before starting
DO_CLEAN_CHECKPOINTS=${DO_CLEAN_CHECKPOINTS:-false} # Wipe checkpoints/${TASK} before starting
DO_CLEAN_LOGS=${DO_CLEAN_LOGS:-false}               # Wipe local training logs
DO_CLEAN_WANDB=${DO_CLEAN_WANDB:-false}             # Wipe wandb logs
DO_CLEAN_RAW_DATA=${DO_CLEAN_RAW_DATA:-false}       # Wipe raw datasets (caution: long re-generation)
DO_CLEAN_PROCESSED_DATA=${DO_CLEAN_PROCESSED_DATA:-false}

# Pipeline Execution Controls
DO_GENERATE=${DO_GENERATE:-true}           # Set to false to reuse existing raw data
DO_PREPROCESS=${DO_PREPROCESS:-true}       # Set to false to skip preprocessing
DO_TRAIN=${DO_TRAIN:-true}                 # Set to false to skip training
DO_EVALUATE=${DO_EVALUATE:-true}           # Set to false to skip evaluation
DO_UNCERTAINTY=${DO_UNCERTAINTY:-true}     # Set to false to skip uncertainty
DO_WARMSTART=${DO_WARMSTART:-true}         # Set to false to skip the warm-start / repair benchmark
DO_ABLATION=${DO_ABLATION:-true}           # Set to false to skip component ablation
DO_STRESS=${DO_STRESS:-true}               # Set to false to skip renewable variability stress benchmark
DO_DEFENSE_PLOTS=${DO_DEFENSE_PLOTS:-true} # Set to false to skip defense & cost figure generation
DO_VERIFY=${DO_VERIFY:-true}               # Verify all 9 models & all PNGs are present and non-blank

echo "=========================================================="
echo "    STARTING PIPELINES (33, 57, 118) | PARALLEL=$PARALLEL"
echo "=========================================================="

# Cleanup background processes on exit (Ctrl+C)
trap "kill 0" EXIT

echo "Performing granular cleanup..."
if [ "$DO_CLEAN_REPORTS" = true ]; then
    echo "🧹 Cleaning reports/${TASK}..."
    if [ "$DO_GENERATE" = true ]; then
        rm -rf "reports/${TASK}"
    else
        # Keep raw-data plots when reusing existing raw data (DO_GENERATE=false)
        for sub in training evaluation uncertainty warmstart ablation quick_compare stress cost defense_figures; do
            rm -rf "reports/${TASK}/${sub}"
        done
        if [ "$DO_PREPROCESS" = true ]; then
            rm -rf "reports/${TASK}/data/prep"
        fi
    fi
fi
if [ "$DO_CLEAN_CHECKPOINTS" = true ]; then echo "🧹 Cleaning checkpoints/${TASK}..."; rm -rf "checkpoints/${TASK}"; fi
if [ "$DO_CLEAN_LOGS" = true ]; then echo "🧹 Cleaning logs..."; make clean-logs; fi
if [ "$DO_CLEAN_WANDB" = true ]; then echo "🧹 Cleaning W&B logs..."; make clean-wandb; fi
if [ "$DO_CLEAN_RAW_DATA" = true ]; then echo "🧹 Cleaning raw data..."; rm -rf "data/raw/${TASK}"; fi
if [ "$DO_CLEAN_PROCESSED_DATA" = true ]; then echo "🧹 Cleaning processed data..."; rm -rf "data/prep/${TASK}"; fi
echo "Cleanup complete."
echo ""

# Create log directories
mkdir -p logs/pipeline_logs

# Define a function that runs the ENTIRE pipeline for a single case
run_case_pipeline() {
    local case_id=$1
    local log_dir="logs/pipeline_logs/${TASK}/case${case_id}"
    mkdir -p "$log_dir"
    local log_prefix="${log_dir}/case${case_id}"
    echo "[Case $case_id] Starting Full Pipeline..."

    # 1. Generate Data (Optional)
    if [ "$DO_GENERATE" = true ]; then
        python scripts/generate_data.py --task $TASK --case $case_id --timesteps $SAMPLES > "${log_prefix}_generation.txt" 2>&1
        if [ $? -ne 0 ]; then echo "❌ [Case $case_id] Failed at Data Generation"; return 1; fi
        echo "✅ [Case $case_id] Data Generation Complete"
    else
        echo "⏭️  [Case $case_id] Skipping Data Generation (DO_GENERATE=false)"
    fi

    # 2. Preprocess Data (Optional)
    if [ "$DO_PREPROCESS" = true ]; then
        python scripts/preprocess_data.py --task $TASK --case $case_id > "${log_prefix}_preprocess.txt" 2>&1
        if [ $? -ne 0 ]; then echo "❌ [Case $case_id] Failed at Preprocessing"; return 1; fi
        echo "✅ [Case $case_id] Preprocessing Complete"
    else
        echo "⏭️  [Case $case_id] Skipping Preprocessing (DO_PREPROCESS=false)"
    fi

    # 3. Train Models (Optional)
    if [ "$DO_TRAIN" = true ]; then
        python scripts/train.py --task $TASK --models "$MODELS" --epochs $EPOCHS --case $case_id > "${log_prefix}_training.txt" 2>&1
        if [ $? -ne 0 ]; then echo "❌ [Case $case_id] Failed at Training"; return 1; fi
        echo "✅ [Case $case_id] Training Complete ($EPOCHS epochs)"
    else
        echo "⏭️  [Case $case_id] Skipping Training (DO_TRAIN=false)"
    fi

    # 4. Evaluation Benchmark
    if [ "$DO_EVALUATE" = true ]; then
        python scripts/evaluate.py --task $TASK --case $case_id --model "$MODELS" > "${log_prefix}_evaluation.txt" 2>&1
        if [ $? -ne 0 ]; then echo "❌ [Case $case_id] Failed at Evaluation"; return 1; fi
        echo "✅ [Case $case_id] Benchmarks Complete"
    else
        echo "⏭️  [Case $case_id] Skipping Evaluation (DO_EVALUATE=false)"
    fi
    
    # 5. Uncertainty Analysis
    if [ "$DO_UNCERTAINTY" = true ]; then
        python scripts/analyze_uncertainty.py --task $TASK --case $case_id --model "$MODELS" > "${log_prefix}_uncertainty.txt" 2>&1
        if [ $? -ne 0 ]; then echo "❌ [Case $case_id] Failed at Uncertainty Analysis"; return 1; fi
        echo "✅ [Case $case_id] Uncertainty Complete"
    else
        echo "⏭️  [Case $case_id] Skipping Uncertainty Analysis (DO_UNCERTAINTY=false)"
    fi

    # 6. Warm-start and predict-then-repair benchmark
    if [ "$DO_WARMSTART" = true ]; then
        local trials=1
        if [ "$TASK" = "pf" ]; then trials=3; fi
        python scripts/benchmark_warmstart.py --task $TASK --case $case_id --models "$MODELS" --samples 60 --trials $trials > "${log_prefix}_warmstart.txt" 2>&1
        if [ $? -ne 0 ]; then echo "❌ [Case $case_id] Failed at Warm-start Benchmark"; return 1; fi
        echo "✅ [Case $case_id] Warm-start Benchmark Complete"
    else
        echo "⏭️  [Case $case_id] Skipping Warm-start Benchmark (DO_WARMSTART=false)"
    fi

    # 7. Component Ablation
    if [ "$DO_ABLATION" = true ]; then
        python scripts/run_ablation.py --task $TASK --case $case_id --seeds 0,1,2 --epochs 15 --warmstart --ws-samples 30 --resume > "${log_prefix}_ablation.txt" 2>&1
        if [ $? -ne 0 ]; then echo "❌ [Case $case_id] Failed at Ablation"; return 1; fi
        echo "✅ [Case $case_id] Ablation Complete"
    else
        echo "⏭️  [Case $case_id] Skipping Ablation (DO_ABLATION=false)"
    fi

    # 8. Renewable Stress Benchmark
    if [ "$DO_STRESS" = true ]; then
        python scripts/benchmark_stress.py --task $TASK --case $case_id --models "$MODELS" > "${log_prefix}_stress.txt" 2>&1
        if [ $? -ne 0 ]; then echo "❌ [Case $case_id] Failed at Stress Benchmark"; return 1; fi
        echo "✅ [Case $case_id] Stress Benchmark Complete"
    else
        echo "⏭️  [Case $case_id] Skipping Stress Benchmark (DO_STRESS=false)"
    fi

    # 9. Defense & Cost Figures
    if [ "$DO_DEFENSE_PLOTS" = true ]; then
        rm -rf "reports/${TASK}/cost/case${case_id}"
        python scripts/plot_opf_defense.py --task $TASK --case $case_id --strict > "${log_prefix}_defense_plots.txt" 2>&1
        if [ $? -ne 0 ]; then echo "❌ [Case $case_id] Failed at Defense & Cost Plots"; return 1; fi
        echo "✅ [Case $case_id] Defense & Cost Plots Complete"
    else
        echo "⏭️  [Case $case_id] Skipping Defense Plots (DO_DEFENSE_PLOTS=false)"
    fi

    # 10. Automated Report & Plot Integrity Verification
    if [ "$DO_VERIFY" = true ]; then
        python scripts/verify_reports.py --task $TASK --cases $case_id --models "$MODELS" > "${log_prefix}_verify.txt" 2>&1
        if [ $? -ne 0 ]; then echo "❌ [Case $case_id] Failed Report/Plot Verification (see ${log_prefix}_verify.txt)"; return 1; fi
        echo "✅ [Case $case_id] Report & Non-Blank Plot Verification Passed"
    fi
    
    echo "🎉 [Case $case_id] PIPELINE FINISHED SUCCESSFULLY!"
}

FAILED=0
if [ "$PARALLEL" = true ]; then
    echo "Launching background pipelines in parallel. Monitor progress in logs/pipeline_logs/ files."
    echo ""
    if [ "$DO_CASE_33" = true ]; then run_case_pipeline 33 & PID33=$!; fi
    if [ "$DO_CASE_57" = true ]; then run_case_pipeline 57 & PID57=$!; fi
    if [ "$DO_CASE_118" = true ]; then run_case_pipeline 118 & PID118=$!; fi
    if [ -n "$PID33" ]; then wait $PID33 || FAILED=1; fi
    if [ -n "$PID57" ]; then wait $PID57 || FAILED=1; fi
    if [ -n "$PID118" ]; then wait $PID118 || FAILED=1; fi
else
    echo "Running pipelines sequentially (set PARALLEL=true to run concurrently). Monitor progress in logs/pipeline_logs/ files."
    echo ""
    if [ "$DO_CASE_33" = true ]; then run_case_pipeline 33 || FAILED=1; fi
    if [ "$DO_CASE_57" = true ]; then run_case_pipeline 57 || FAILED=1; fi
    if [ "$DO_CASE_118" = true ]; then run_case_pipeline 118 || FAILED=1; fi
fi

echo ""
if [ $FAILED -ne 0 ]; then
    echo "=========================================================="
    echo "   ❌ ONE OR MORE PIPELINES FAILED! Check logs/pipeline_logs/"
    echo "=========================================================="
    exit 1
fi
echo "=========================================================="
echo "          ALL PIPELINES COMPLETE & VERIFIED!"
echo "=========================================================="
