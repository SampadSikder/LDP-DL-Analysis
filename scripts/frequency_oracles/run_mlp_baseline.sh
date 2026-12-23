#!/usr/bin/env bash
# MLP baseline of the MSE threshold study (method: attacker_detector/frequency_oracles/studies/mlp_baseline/study.py).
# For every FT-Transformer drawn in a baseline/ figure, an MLP with the same four features, training rows, z-score,
# training settings, MSE-threshold rule, validation runs and held-out users. Only the network differs.
#
#   bash scripts/frequency_oracles/run_mlp_baseline.sh            # everything, foreground; run it again to continue
#   bash scripts/frequency_oracles/run_mlp_baseline.sh plan       # only: models to train, simulated runs still stored
#
# The finished run directories are only read: results/mse_threshold_study, olh_user_, hst_user_olh_server_apa_,
# oue_olh_server_resim_, fixed_eps_, eps_1_2_4_6_, rappor_f5_ and rappor_f5_eps_1_2_4_mse_threshold_study, the threshold
# studies they were built on, high_beta_sweep and rappor_f5_high_beta_sweep. If one is missing, init says which and
# creates nothing (UNITS="..." limits the study to some of them).
#
# Stages (default: check init plan simulate train select score table pack; a finished init is skipped):
#   check     tests/mlp_baseline (CPU)
#   plan      models per version; simulated runs needed, still stored, to simulate again
#   simulate  only the runs that are no longer stored, from their designs and seeds (CPU; nothing if all are there)
#   train     the MLPs on the GPUs in GPUS; finished models are skipped
#   select    MSE thresholds on the validation runs of each model's own settings
#   score     on the held-out runs of every study, the higher-beta sweeps and the higher-epsilon runs
#   table     scores/scored_runs.csv; checks that every MLP had the training rows and z-score of its FT-Transformer
#   pack      results/mlp_baseline.tar.gz without the simulated runs
#
# Env: PY, GPUS (default "2"), JOBS (default 4), SHARDS (default 8), PROC (default 4), RUN_NAME (default mlp_baseline),
#      UNITS (main olh_user resim resim_oue fixed_eps rappor higheps rappor_higheps), SKIP_TESTS=1.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/python_env.sh
GPUS=${GPUS-2}                       # GPUS= (empty) runs on the CPU
JOBS=${JOBS:-4}
SHARDS=${SHARDS:-8}
PROC=${PROC:-4}
GPU_LIST=($GPUS)
RUN_DIR=results/${RUN_NAME:-mlp_baseline}
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/mpl_$USER} PYTHONDONTWRITEBYTECODE=1
say () { echo "[$(date '+%F %T')] $*"; }
study () { "$PY" -m attacker_detector.frequency_oracles.studies.mlp_baseline.study "$@" --run-dir "$RUN_DIR"; }

STAGES=("$@"); (( ${#STAGES[@]} )) || STAGES=(check init plan simulate train select score table pack)
for s in "${STAGES[@]}"; do
  case $s in check|init|plan|simulate|train|select|score|table|pack) ;; *) echo "unknown stage: $s"; exit 1 ;; esac
done

progress () {   # one number: what stage $1 has finished
  case $1 in
    simulate) find "$RUN_DIR/simulated_runs" -name '*.npz' ! -name '*.tmp.npz' ;;
    train)    grep -rls '"status": "complete"' --include=variant.json "$RUN_DIR/variants" ;;
    select)   find "$RUN_DIR/thresholds" -name threshold_mse.json ;;
    score)    find "$RUN_DIR/scores" -path '*/cells/*.csv' ;;
  esac 2>/dev/null | wc -l | tr -d ' '
}

shards () {   # $1 = stage, $2 = processes, $3 = gpu|cpu
  local stage=$1 k=$2 gpu=$3 i dev pids=() bad=0
  say "$stage: $k processes on ${gpu/gpu/GPU(s) ${GPU_LIST[*]:-none, CPU}} (logs: $RUN_DIR/logs/${stage}_shard*.log)"
  for (( i = 0; i < k; i++ )); do
    dev=; [[ $gpu == gpu && ${#GPU_LIST[@]} -gt 0 ]] && dev=${GPU_LIST[$(( i % ${#GPU_LIST[@]} ))]}
    CUDA_VISIBLE_DEVICES=$dev study "$stage" --shard "$i" --num-shards "$k" --processors "$PROC" \
      > "$RUN_DIR/logs/${stage}_shard$i.log" 2>&1 &
    pids+=($!)
  done
  for i in "${!pids[@]}"; do
    while kill -0 "${pids[$i]}" 2>/dev/null; do sleep 5; printf '\r  %s finished' "$(progress "$stage")"; done
    wait "${pids[$i]}" || { bad=1; printf '\n'; say "  $stage shard $i had failures -- grep -A8 FAILED $RUN_DIR/logs/${stage}_shard$i.log"; }
  done
  printf '\n'
  return $bad
}

run_stage () {
  case $1 in
    check)
      [[ ${SKIP_TESTS:-0} == 1 ]] && { say "check: skipped (SKIP_TESTS=1)"; return 0; }
      say "check: tests/mlp_baseline"
      CUDA_VISIBLE_DEVICES= "$PY" -m unittest discover -s tests/mlp_baseline -t . 2>&1 | grep -E "^(Ran|OK|FAILED|FAIL:|ERROR:)"
      return "${PIPESTATUS[0]}" ;;
    init)
      [[ -f $RUN_DIR/study_config.json ]] && { say "init: $RUN_DIR is there, continuing it"; return 0; }
      # shellcheck disable=SC2086
      study init ${UNITS:+--units $UNITS} ;;
    plan)     study plan ;;
    simulate) shards simulate "$SHARDS" cpu ;;
    train)    shards train "$JOBS" gpu ;;
    select)   shards select "$JOBS" gpu ;;
    score)    shards score "$JOBS" gpu ;;
    table)    study table 2>&1 | tee "$RUN_DIR/logs/table.log"; return "${PIPESTATUS[0]}" ;;
    pack)
      tar czf "$RUN_DIR.tar.gz.tmp" -C results --exclude="$(basename "$RUN_DIR")/simulated_runs" "$(basename "$RUN_DIR")" \
        && mv "$RUN_DIR.tar.gz.tmp" "$RUN_DIR.tar.gz" || return 1
      say "pack: $RUN_DIR.tar.gz ($(du -h "$RUN_DIR.tar.gz" | cut -f1))" ;;
  esac
}

if [[ ! -f $RUN_DIR/study_config.json && " ${STAGES[*]} " != *" init "* ]]; then
  run_stage init || exit 1
fi
for s in "${STAGES[@]}"; do
  t0=$SECONDS
  run_stage "$s" || { say "stage $s FAILED; run the script again (finished work is skipped)"; exit 1; }
  say "stage $s done in $(( (SECONDS - t0) / 60 )) min"
done
