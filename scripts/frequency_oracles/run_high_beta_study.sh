#!/usr/bin/env bash
# Higher-beta sweeps of the MSE threshold study (method: attacker_detector/frequency_oracles/studies/high_beta_sweep/study.py).
# No model is trained: the pooled-beta models of the finished MSE threshold studies (results/mse_threshold_study for
# OUE, HST-User, OLH-Server, HST-Server; results/olh_user_mse_threshold_study for OLH-User), at their frozen
# thresholds (probability 0.5 and the MSE threshold), are scored on new held-out runs; Diffstats and FIAD are
# flagged on the same runs.
#   beta 0.10, 0.15, 0.20: epsilon 0.1 ... 3.0 at r' 4 and r' 2 ... 8 at epsilon 1
#   beta 0.05: epsilon 1.5 ... 3.0 at r' 4 (pooled model next to the higher-epsilon models of run_high_eps_study.sh)
#   (config scripts/threshold_scaling_study/high_beta_sweep.json; 1161 held-out runs, 129 per attack and protocol)
#
#   bash scripts/frequency_oracles/run_high_beta_study.sh          # foreground; run it again to continue (finished runs and cells are skipped)
#
# simulate needs no model, so this runs next to scripts/frequency_oracles/run_olh_user_study.sh. score scores every root whose MSE run
# is finished and names the ones still waiting: run this script again once the OLH-User run is done.
#
# Env: PY, GPUS (default "2"), JOBS (default 4), SHARDS (default 8), PROC (default 4), RUN_NAME (default
#      high_beta_sweep). FIAD makes simulate long (about 35 h at SHARDS=8; SHARDS=16 halves it if the CPUs are free).
#      SOURCE_DIRS (MSE run directories whose roots replace those of the config; init only), BASELINES (init: the
#      baselines flagged on every run, default "diffstats fiad"; Bloom-filter RAPPOR runs with
#      BASELINES="" and flags both later, scripts/frequency_oracles/run_rappor_study.sh baselines).
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/python_env.sh
GPUS=${GPUS-2}
JOBS=${JOBS:-4}
SHARDS=${SHARDS:-8}
PROC=${PROC:-4}
GPU_LIST=($GPUS)
RUN_DIR=results/${RUN_NAME:-high_beta_sweep}
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/mpl_$USER} PYTHONDONTWRITEBYTECODE=1
say () { echo "[$(date '+%F %T')] $*"; }
study () { "$PY" -m attacker_detector.frequency_oracles.studies.high_beta_sweep.study "$@" --run-dir "$RUN_DIR"; }

shards () {   # $1 = stage, $2 = processes, $3 = gpu|cpu
  local stage=$1 k=$2 gpu=$3 i pids=() bad=0
  for (( i = 0; i < k; i++ )); do
    if [[ $gpu == gpu ]]; then dev=${GPU_LIST[$(( i % (${#GPU_LIST[@]} > 0 ? ${#GPU_LIST[@]} : 1) ))]:-}; else dev=; fi
    CUDA_VISIBLE_DEVICES=$dev study "$stage" --shard "$i" --num-shards "$k" --processors "$PROC" \
      > "$RUN_DIR/logs/${stage}_shard$i.log" 2>&1 &
    pids+=($!)
  done
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { bad=1; say "  $stage shard $i had failures -- grep -A8 FAILED $RUN_DIR/logs/${stage}_shard$i.log"; }
  done
  return $bad
}

if [[ ! -f $RUN_DIR/study_config.json ]]; then
  # shellcheck disable=SC2086
  study init ${SOURCE_DIRS:+--sources $SOURCE_DIRS} ${BASELINES+--baselines $BASELINES} || exit 1
fi
study plan
say "simulate: $SHARDS shards x $PROC threads, the baselines of init on every run (logs: $RUN_DIR/logs/simulate_shard*.log)"
shards simulate "$SHARDS" cpu || { say "simulate: some runs failed; run the script again (finished runs are skipped)"; exit 1; }
say "simulate: $(find "$RUN_DIR/simulated_runs" -name '*.npz' ! -name '*.tmp.npz' | wc -l) runs stored"
say "score: the pooled-beta model on every root whose MSE run is finished"
shards score "$JOBS" gpu || say "score: some cells failed (see the logs)"
grep -h "models not there yet" "$RUN_DIR"/logs/score_shard*.log | sort -u
study table
tar czf "$RUN_DIR.tar.gz.tmp" -C results --exclude="$(basename "$RUN_DIR")/simulated_runs" "$(basename "$RUN_DIR")" \
  && mv "$RUN_DIR.tar.gz.tmp" "$RUN_DIR.tar.gz"
say "pack: $RUN_DIR.tar.gz"
