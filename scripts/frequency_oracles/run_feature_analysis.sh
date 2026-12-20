#!/usr/bin/env bash
# Feature analysis on the lab server (method: attacker_detector/frequency_oracles/studies/feature_analysis/study.py): from the sixteen initial
# features to the current four. Correlation, XGBoost importance, and FT-Transformer CLS attention rollout plus
# permutation importance, cross-dataset and in-distribution, for MGA-A and APA on OUE, HST-User, OLH-User,
# OLH-Server and HST-Server (MGA-A only). Nothing is trained except the XGBoost models; checkpoints are read.
#
#   bash scripts/frequency_oracles/run_feature_analysis.sh all                  # foreground
#   tail -f results/feature_analysis/logs/*_shard*.log        # per-run / per-model progress (second terminal)
#
# Every invocation writes to a NEW directory results/<RUN_NAME> (default feature_analysis; no timestamp) and
# stops if it exists. An interrupted invocation is continued with RESUME=<its run directory> and the remaining
# stages (finished runs, XGBoost jobs and models are skipped):
#   RESUME=results/feature_analysis bash scripts/frequency_oracles/run_feature_analysis.sh simulate correlation xgboost attention table pack
#
# Stages (`all` = check init plan simulate correlation xgboost attention table pack):
#   check        unit tests of this analysis (CPU, a few minutes)
#   init         create the run directory; find the checkpoints (sha256 recorded); check the planned seeds
#                against the threshold and scaling study's plan
#   plan         runs per attack, role and protocol
#   simulate     one training and one held-out run per attack x protocol x dataset at the default point
#                (54 runs of 500,000 users), every feature column stored; SHARDS processes x PROC threads
#   correlation  feature-feature and feature-label correlation, dataset shift (CPU, one process)
#   xgboost      7 feature sets x 2 kinds x 27 cells, JOBS processes x THREADS threads (CPU)
#   attention    every checkpoint on its held-out run, spread over GPUS
#   table        <run directory>/tables/*.csv
#   pack         results/<RUN_NAME>.tar.gz without the simulated runs
#
# Env: PY, GPUS (default: every GPU nvidia-smi lists; empty = CPU), SHARDS (default 8), PROC (default 4),
#      JOBS (default 6), THREADS (default 8), TRAIN_GRID (default | source_beta: the training runs of every
#      source-beta configuration instead of the default point only), N (users per run; default the design's
#      500,000), PERM_REPEATS (5), PERM_CAP (200000), RUN_NAME, RESUME, SKIP_TESTS=1.
#      Checkpoints: TS_RUN (threshold and scaling study run directory; default: the results/threshold_and_scaling_study*
#      directory holding variants/fixed_beta__four_features_unscaled), OLH_TS_RUN (default
#      results/olh_user_threshold_study), V2_ROOT_MGA / V2_ROOT_APA (14-feature models; default
#      results/oat_v3_n500k, results/oat_apa_n500k), V2_DATA_MGA / V2_DATA_APA (their data, for norm_stats.json;
#      default output/oat_v3_n500k, output/oat_apa_n500k). A missing one is reported by init and left out.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1

CONDA_BASE=${CONDA_BASE:-/home/boby/miniconda3}
PY=${PY:-$CONDA_BASE/envs/attacker-detector/bin/python}
if [[ -z ${GPUS+x} ]]; then
  GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr '\n' ' ')
fi
GPU_LIST=($GPUS)
SHARDS=${SHARDS:-8}
PROC=${PROC:-4}
JOBS=${JOBS:-6}
THREADS=${THREADS:-8}
TRAIN_GRID=${TRAIN_GRID:-default}
RES=${STUDY_RESULTS:-results}
RUNS_LOG=$RES/feature_analysis_runs.log
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/mpl_$USER} PYTHONDONTWRITEBYTECODE=1
say () { echo "[$(date '+%F %T')] $*"; }
fa () { "$PY" -m attacker_detector.frequency_oracles.studies.feature_analysis.study "$@" --run-dir "$RUN_DIR"; }

STAGES=("$@")
(( ${#STAGES[@]} )) || { sed -n '2,36p' "$0"; exit 1; }
if [[ -n ${RESUME:-} ]]; then
  RUN_DIR=${RESUME%/}
  [[ -f $RUN_DIR/analysis_config.json ]] || { echo "RESUME=$RUN_DIR is not a run directory of the feature analysis"; exit 1; }
  [[ ${STAGES[*]} == all ]] && STAGES=(plan simulate correlation xgboost attention table pack)
  for s in "${STAGES[@]}"; do [[ $s == init ]] && { echo "init creates a new directory; drop it when resuming"; exit 1; }; done
else
  RUN_DIR=$RES/${RUN_NAME:-feature_analysis}
  [[ -e $RUN_DIR ]] && { echo "$RUN_DIR already exists; choose another RUN_NAME or continue it with RESUME=$RUN_DIR"; exit 1; }
  [[ ${STAGES[*]} == all ]] && STAGES=(check init plan simulate correlation xgboost attention table pack)
  [[ " ${STAGES[*]} " == *" init "* ]] || { echo "a new invocation needs the init stage (or RESUME=<run directory>)"; exit 1; }
fi
for s in "${STAGES[@]}"; do
  case $s in check|init|plan|simulate|correlation|xgboost|attention|table|pack) ;; *) echo "unknown stage: $s"; exit 1 ;; esac
done
TARBALL=$RES/$(basename "$RUN_DIR").tar.gz

find_ts_run () {   # the threshold and scaling study run directory that holds the current four-feature models
  local d
  for d in "$RES"/threshold_and_scaling_study "$RES"/threshold_and_scaling_study_*; do
    [[ -f $d/study_config.json && -d $d/variants/fixed_beta__four_features_unscaled ]] && { echo "$d"; return; }
  done
}

failures () {
  awk '/^(FAIL|ERROR): /{p=1} /^Ran /{p=0} p' "$1" | grep . || tail -40 "$1"
  grep -h "^Ran\|^FAILED" "$1"
}

stage_check () {
  [[ ${SKIP_TESTS:-0} == 1 ]] && { say "check: skipped (SKIP_TESTS=1)"; return 0; }
  "$PY" -c "import xgboost, sklearn, scipy, torch" 2>/dev/null \
    || { say "check: xgboost missing in $PY -- install it with: $PY -m pip install xgboost"; return 1; }
  local log; log=$(mktemp)
  say "check: tests/feature_analysis"
  CUDA_VISIBLE_DEVICES=${GPU_LIST[0]:-} "$PY" -m unittest discover -s tests/feature_analysis -t . > "$log" 2>&1 \
    || { failures "$log"; say "tests FAILED (tests/feature_analysis)"; return 1; }
  grep -h "^Ran\|^OK" "$log"; rm -f "$log"
}

stage_init () {
  local ts=${TS_RUN:-$(find_ts_run)} olh=${OLH_TS_RUN:-$RES/olh_user_threshold_study} a=()
  if [[ -n $ts ]]; then a+=(--ts-run "${ts%/}"); say "init: current four-feature models from ${ts%/}"
  else say "init: WARNING no threshold and scaling study run directory found (set TS_RUN)"; fi
  if [[ -f $olh/study_config.json ]]; then a+=(--ts-run "${olh%/}"); say "init: OLH-User models from ${olh%/}"
  else say "init: WARNING $olh not found: no OLH-User FT-Transformer models (set OLH_TS_RUN)"; fi
  a+=(--v2-root "mga-a=${V2_ROOT_MGA:-$RES/oat_v3_n500k}" --v2-root "apa=${V2_ROOT_APA:-$RES/oat_apa_n500k}"
      --v2-data "mga-a=${V2_DATA_MGA:-output/oat_v3_n500k}" --v2-data "apa=${V2_DATA_APA:-output/oat_apa_n500k}"
      --train-grid "$TRAIN_GRID" --perm-repeats "${PERM_REPEATS:-5}" --perm-cap "${PERM_CAP:-200000}")
  [[ -n ${N:-} ]] && a+=(--n "$N")
  fa init "${a[@]}" || return 1
  echo "$(date '+%F %T') run directory: $RUN_DIR" >> "$RUNS_LOG"
}

stage_plan () { fa plan; }

shards () {   # $1 = stage, $2 = processes, $3 = "gpu" to spread them over GPUS, rest = extra arguments
  local stage=$1 k=$2 gpu=$3 i pids=() bad=0; shift 3
  for (( i = 0; i < k; i++ )); do
    if [[ $gpu == gpu ]]; then
      CUDA_VISIBLE_DEVICES=${GPU_LIST[$(( i % (${#GPU_LIST[@]} > 0 ? ${#GPU_LIST[@]} : 1) ))]:-} \
        fa "$stage" --shard "$i" --num-shards "$k" "$@" > "$RUN_DIR/logs/${stage}_shard$i.log" 2>&1 &
    else
      CUDA_VISIBLE_DEVICES= fa "$stage" --shard "$i" --num-shards "$k" "$@" > "$RUN_DIR/logs/${stage}_shard$i.log" 2>&1 &
    fi
    pids+=($!)
  done
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { bad=1; say "  $stage shard $i had failures -- grep -A8 FAILED $RUN_DIR/logs/${stage}_shard$i.log"; }
  done
  return $bad
}

progress () {   # $1 = what, $2 = directory, $3 = file pattern, $4 = total; prints a count every 60 s until killed
  local s=
  trap '[[ -n $s ]] && kill $s 2>/dev/null; exit 0' TERM   # its sleep must not keep the log pipe open
  while :; do
    sleep 60 & s=$!; wait $s
    say "  $1: $(find "$2" -name "$3" ! -name '*.tmp*' 2>/dev/null | wc -l | tr -d ' ') of $4"
  done
}

total_of () { fa plan | awk -v k="$1=" '/^TOTALS/{for(i=2;i<=NF;i++) if(index($i,k)==1) print substr($i,length(k)+1)}'; }

stage_simulate () {
  local total; total=$(total_of runs)
  say "simulate: $total runs, $SHARDS shards x $PROC threads (logs: $RUN_DIR/logs/simulate_shard*.log)"
  progress "runs stored" "$RUN_DIR/runs" '*.npz' "$total" & local mon=$!
  shards simulate "$SHARDS" cpu --processors "$PROC"; local rc=$?
  kill $mon 2>/dev/null
  say "simulate: $(find "$RUN_DIR/runs" -name '*.npz' ! -name '*.tmp.npz' | wc -l) runs stored"
  (( rc )) && say "simulate: some runs failed; run the stage again (RESUME=$RUN_DIR), finished runs are skipped"
  return $rc
}

stage_correlation () { fa correlation 2>&1 | tee "$RUN_DIR/logs/correlation.log"; return "${PIPESTATUS[0]}"; }

stage_xgboost () {
  say "xgboost: $JOBS processes x $THREADS threads (logs: $RUN_DIR/logs/xgboost_shard*.log)"
  progress "XGBoost jobs done" "$RUN_DIR/xgboost" '*.json' "$(total_of xgboost)" & local mon=$!
  shards xgboost "$JOBS" cpu --threads "$THREADS"; local rc=$?
  kill $mon 2>/dev/null
  return $rc
}

stage_attention () {
  local k=$(( ${#GPU_LIST[@]} > 0 ? ${#GPU_LIST[@]} : 1 ))
  say "attention: $k processes on GPUs '${GPUS}' (logs: $RUN_DIR/logs/attention_shard*.log)"
  progress "models done" "$RUN_DIR/attention" '*.json' "$(total_of models)" & local mon=$!
  shards attention "$k" gpu; local rc=$?
  kill $mon 2>/dev/null
  return $rc
}

stage_table () { fa table 2>&1 | tee "$RUN_DIR/logs/table.log"; return "${PIPESTATUS[0]}"; }

stage_pack () {
  tar czf "$TARBALL.tmp" -C "$RES" --exclude="$(basename "$RUN_DIR")/runs/*/*/*/*.npz" "$(basename "$RUN_DIR")" \
    && mv "$TARBALL.tmp" "$TARBALL" || return 1
  say "pack: $TARBALL ($(du -h "$TARBALL" | cut -f1)) -- on your machine, from the repository root:"
  say "  scp <server>:$(cd "$RES" && pwd)/$(basename "$TARBALL") results/ && tar xzf results/$(basename "$TARBALL") -C results"
  say "  python scripts/plots/make_feature_analysis_figures.py results/$(basename "$RUN_DIR")"
}

echo "=== run_feature_analysis.sh ${STAGES[*]}  run directory: $RUN_DIR"
PRE=$(mktemp)
for s in "${STAGES[@]}"; do
  t0=$SECONDS
  if [[ -d $RUN_DIR/logs ]]; then
    { say "--- stage $s"; "stage_$s"; } 2>&1 | tee -a "$RUN_DIR/logs/launcher.log"; rc=${PIPESTATUS[0]}
  else
    { say "--- stage $s"; "stage_$s"; } 2>&1 | tee -a "$PRE"; rc=${PIPESTATUS[0]}
    [[ -d $RUN_DIR/logs ]] && { cat "$PRE" >> "$RUN_DIR/logs/launcher.log"; : > "$PRE"; }
  fi
  if (( rc )); then
    if [[ -d $RUN_DIR/logs ]]; then
      say "stage $s FAILED" | tee -a "$RUN_DIR/logs/launcher.log"
    else
      mkdir -p "$RES"; { echo "$(date '+%F %T') stage $s FAILED before a run directory existed:"; cat "$PRE"; } >> "$RUNS_LOG"
    fi
    rm -f "$PRE"; echo "stage $s FAILED (run directory: $RUN_DIR; see $RUNS_LOG or $RUN_DIR/logs/launcher.log)"; exit 1
  fi
  [[ -d $RUN_DIR/logs ]] && say "stage $s done in $(( (SECONDS - t0) / 60 )) min" | tee -a "$RUN_DIR/logs/launcher.log"
done
rm -f "$PRE"
[[ -d $RUN_DIR/logs ]] && say "=== done: $RUN_DIR" >> "$RUN_DIR/logs/launcher.log"
echo "=== done: $RUN_DIR"
