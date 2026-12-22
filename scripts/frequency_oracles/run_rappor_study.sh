#!/usr/bin/env bash
# Bloom-filter RAPPOR under the MSE threshold and scaling study (GPU): both attacks (the Bloom-filter
# RAPPOR adaptations of MGA-A and APA), in-distribution and cross-dataset models, the four versions of the other
# frequency oracles (fixed / pooled attacker share x fixed / MSE threshold).
#
# Parts (default: params main high_eps cross_section_high_eps high_beta baselines):
#   params    unit tests of tests/rappor; the resolved parameter table of every experimental epsilon (requested and
#             achieved epsilon, f, p, q, h) and the mechanism validation of each feasible setting
#             -> results/rappor_epsilon_validation. Training does not start if a setting fails.
#   main      epsilon 0.1 to 1.0 with the attacker-share and r' sweeps at epsilon 1 (roots rappor_mga-a,
#             rappor_apa; the grid of the OLH-User study):
#               1. threshold and scaling study: every run is simulated with fresh reports for its own epsilon; trained
#                  on the four features: the fixed-share and pooled-share models and the model trained at epsilon 1
#                  only (the cross-section over epsilon; 36 models) -> results/rappor_<variant>_threshold_study
#               2. MSE threshold study on those models: MSE cut-offs, scoring on the held-out runs (the runs of
#                  step 1 are linked) -> results/rappor_<variant>_mse_threshold_study (+ .tar.gz)
#             A run directory of an earlier invocation without the epsilon-1 model gets it added (extend).
#   high_eps  epsilon 1, 2, 4 (roots rappor_eps_1_2_4_mga-a, rappor_eps_1_2_4_apa; the higher-epsilon study
#             without epsilon 6, which the fixed f = 0.5 and h = 2 cannot reach), the same two steps with the
#             fixed-share and pooled-share models -> results/rappor_<variant>_eps_1_2_4_{threshold,mse_threshold}_study
#   cross_section_high_eps
#             the models of main (epsilon-1, fixed-share and pooled-share) at their frozen thresholds on the held-out
#             runs of high_eps; nothing simulated or trained, minutes -> results/rappor_<variant>_cross_section_high_eps
#   high_beta the pooled-share model of main on new held-out runs at beta 0.10, 0.15, 0.20 (epsilon 0.1 to 3.0 at
#             r' 4, r' 2 to 8 at epsilon 1) and at beta 0.05 for epsilon 1.5 to 3.0; 258 runs simulated, nothing
#             trained -> results/rappor_<variant>_high_beta_sweep (+ .tar.gz)
#   baselines FIAD and Diffstats on the held-out runs of main, high_eps and high_beta (CPU only; the reports are
#             simulated again from their seeds, so they are the ones the models were scored on; nothing trained). What
#             the two detectors read on RAPPOR reports: baselines/rappor_inputs.py. The cross-section at higher
#             epsilon uses the rows of high_eps -> <run directory>/baseline_runs, results/rappor_<variant>_baselines.tar.gz
# <variant> = f5 for the default target block; the F4 runs carry no variant in their names.
#
#   bash scripts/frequency_oracles/run_rappor_study.sh              # all parts, foreground; run again to continue
#   bash scripts/frequency_oracles/run_rappor_study.sh params       # table and validation only (CPU, about a minute)
#   VARIANT=F5 bash scripts/frequency_oracles/run_rappor_study.sh main
#
# Env: VARIANT (target-block estimator of the four features: F5 default, F4, F6, F7; every variant other than F4 writes
#      to results/rappor_<variant>_... and simulates the same reports), FOLDS (cross-fitted features, default 0),
#      and, passed on, PY, GPUS (default "2"), JOBS, SHARDS, PROC, SKIP_TESTS=1.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
source scripts/python_env.sh
export GPUS=${GPUS-2}
VARIANT=${VARIANT:-F5}
case $VARIANT in F4|F5|F6|F7) ;; *) echo "VARIANT must be F4, F5, F6 or F7"; exit 1 ;; esac
TAG=rappor; [[ $VARIANT == F4 ]] || TAG=rappor_$(echo "$VARIANT" | tr '[:upper:]' '[:lower:]')
MODELS="fixed_beta__four_features_unscaled pooled_beta__four_features_unscaled"
FIXED_EPS=fixed_eps__four_features_unscaled
say () { echo "[$(date '+%F %T')] $*"; }

PARTS=("$@"); (( ${#PARTS[@]} )) || PARTS=(params main high_eps cross_section_high_eps high_beta baselines)
for p in "${PARTS[@]}"; do
  case $p in params|main|high_eps|cross_section_high_eps|high_beta|baselines) ;;
    *) echo "unknown part: $p (params, main, high_eps, cross_section_high_eps, high_beta, baselines)"; exit 1 ;; esac
done

study () {   # $1 = part name, $2 = roots, $3 = threshold run directory, $4 = MSE run directory, $5 = trained variants
  local T=$3 M=$4 V=$5
  say "=== $1, step 1: models ($T)"
  if [[ -d $T ]]; then      # extend: variants the directory does not have yet (none: nothing changes)
    RESUME=$T VARIANTS="$V" bash scripts/frequency_oracles/run_threshold_scaling_study.sh extend plan simulate train select || { say "$1: step 1 failed"; return 1; }
  else
    ROOTS="$2" TRAINED_VARIANTS="$V" NO_REUSED_MODELS=1 BASELINES="" RAPPOR_VARIANT=$VARIANT \
      RAPPOR_FOLDS=${FOLDS:-0} RUN_NAME=$(basename "$T") \
      bash scripts/frequency_oracles/run_threshold_scaling_study.sh check init plan simulate train select || { say "$1: step 1 failed"; return 1; }
  fi
  say "=== $1, step 2: MSE thresholds and scoring ($M)"
  if [[ -d $M ]]; then
    "$PY" -m attacker_detector.frequency_oracles.studies.mse_threshold.study extend --run-dir "$M" || { say "$1: step 2 failed"; return 1; }
    RESUME=$M bash scripts/frequency_oracles/run_mse_threshold_study.sh plan simulate select score table pack || { say "$1: step 2 failed"; return 1; }
  else
    SOURCE=$T RUN_NAME=$(basename "$M") BASELINES="" \
      bash scripts/frequency_oracles/run_mse_threshold_study.sh check init plan simulate select score table pack || { say "$1: step 2 failed"; return 1; }
  fi
  say "$1 done: $M.tar.gz"
}

baselines () {   # $1 = study module, $2 = run directory: both detectors on its held-out runs, SHARDS processes
  local k=${SHARDS:-8} i pids=() bad=0
  [[ -f $2/study_config.json ]] || { say "baselines needs $2: run its part first"; return 1; }
  mkdir -p "$2/logs"
  say "=== baselines: FIAD and Diffstats on the held-out runs of $2, $k processes (logs: $2/logs/baselines_shard*.log)"
  for (( i = 0; i < k; i++ )); do
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      "$PY" -m "attacker_detector.frequency_oracles.studies.$1.study" baselines --run-dir "$2" \
      --methods fiad diffstats --processors 1 --shard "$i" --num-shards "$k" > "$2/logs/baselines_shard$i.log" 2>&1 &
    pids+=($!)
  done
  for i in "${!pids[@]}"; do
    while kill -0 "${pids[$i]}" 2>/dev/null; do
      sleep 5; printf '\r  %s runs stored' "$(find "$2/baseline_runs" -name '*.csv' 2>/dev/null | wc -l | tr -d ' ')"
    done
    wait "${pids[$i]}" || { bad=1; printf '\n'; say "  shard $i had failures -- grep -A8 FAILED $2/logs/baselines_shard$i.log"; }
  done
  printf '\n'
  return $bad
}

for p in "${PARTS[@]}"; do
  case $p in
    params)
      if [[ ${SKIP_TESTS:-0} != 1 ]]; then
        say "=== params: tests/rappor"
        CUDA_VISIBLE_DEVICES= "$PY" -m unittest discover -s tests/rappor -t . 2>&1 | grep -E "^(Ran|OK|FAILED|FAIL:|ERROR:)"
        [[ ${PIPESTATUS[0]} == 0 ]] || { say "tests/rappor FAILED"; exit 1; }
      fi
      say "=== params: resolved parameters and mechanism validation (results/rappor_epsilon_validation)"
      "$PY" -m attacker_detector.frequency_oracles.studies.rappor.epsilon_validation \
        --output results/rappor_epsilon_validation --processes "${PROC:-4}" \
        | grep -vE "^ +\[[0-9]+/|^Bloom-filter RAPPOR validation|^  d=|populations x|^Done in|^  (Tables|Report)"
      [[ ${PIPESTATUS[0]} == 0 ]] || { say "a RAPPOR setting failed its mechanism validation; nothing is trained"; exit 1; } ;;
    main)
      study main "rappor_mga-a rappor_apa" results/${TAG}_threshold_study results/${TAG}_mse_threshold_study \
        "$MODELS $FIXED_EPS" || exit 1 ;;
    high_eps)
      study high_eps "rappor_eps_1_2_4_mga-a rappor_eps_1_2_4_apa" results/${TAG}_eps_1_2_4_threshold_study \
        results/${TAG}_eps_1_2_4_mse_threshold_study "$MODELS" || exit 1 ;;
    cross_section_high_eps)
      for d in results/${TAG}_mse_threshold_study results/${TAG}_eps_1_2_4_mse_threshold_study; do
        [[ -f $d/study_config.json ]] || { say "cross_section_high_eps needs $d: run the parts main and high_eps first"; exit 1; }
      done
      say "=== cross_section_high_eps: models of main on the held-out runs of high_eps"
      RUN_NAME=${TAG}_cross_section_high_eps HELDOUT=results/${TAG}_eps_1_2_4_mse_threshold_study \
        SOURCE_DIRS=results/${TAG}_mse_threshold_study bash scripts/frequency_oracles/run_cross_section_high_eps.sh || exit 1 ;;
    high_beta)
      [[ -f results/${TAG}_mse_threshold_study/study_config.json ]] || { say "high_beta needs results/${TAG}_mse_threshold_study: run the part main first"; exit 1; }
      say "=== high_beta: the pooled-share model of main at beta 0.10, 0.15, 0.20"
      RUN_NAME=${TAG}_high_beta_sweep SOURCE_DIRS=results/${TAG}_mse_threshold_study BASELINES="" \
        bash scripts/frequency_oracles/run_high_beta_study.sh || exit 1 ;;
    baselines)
      rc=0
      baselines threshold_scaling results/${TAG}_threshold_study || rc=1
      baselines threshold_scaling results/${TAG}_eps_1_2_4_threshold_study || rc=1
      baselines high_beta_sweep results/${TAG}_high_beta_sweep || rc=1
      (( rc )) && { say "baselines: not complete; run this part again (finished runs are skipped)"; exit 1; }
      tar czf results/${TAG}_baselines.tar.gz -C results ${TAG}_threshold_study/baseline_runs \
        ${TAG}_eps_1_2_4_threshold_study/baseline_runs ${TAG}_high_beta_sweep/baseline_runs || exit 1
      say "baselines done: results/${TAG}_baselines.tar.gz" ;;
  esac
done
say "done"
