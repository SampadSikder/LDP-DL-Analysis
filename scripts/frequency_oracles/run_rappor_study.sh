#!/usr/bin/env bash
# Bloom-filter RAPPOR under the MSE threshold and scaling study (lab server, GPU): both attacks (the Bloom-filter
# RAPPOR adaptations of MGA-A and APA), in-distribution and cross-dataset models, the four versions of the other
# frequency oracles (fixed / pooled attacker share x fixed / MSE threshold).
#
# Parts (default: params main high_eps):
#   params    unit tests of tests/rappor; the resolved parameter table of every experimental epsilon (requested and
#             achieved epsilon, f, p, q, h) and the mechanism validation of each feasible setting
#             -> results/rappor_epsilon_validation. Training does not start if a setting fails.
#   main      epsilon 0.1 to 1.0 with the attacker-share and r' sweeps at epsilon 1 (roots rappor_mga-a,
#             rappor_apa; the grid of the OLH-User study):
#               1. threshold and scaling study: every run is simulated with fresh reports for its own epsilon, the
#                  fixed-share and pooled-share models are trained on the four features (24 models)
#                  -> results/rappor_threshold_study
#               2. MSE threshold study on those models: MSE cut-offs, scoring on the held-out runs (the runs of
#                  step 1 are linked) -> results/rappor_mse_threshold_study (+ .tar.gz)
#   high_eps  epsilon 1, 2, 4 (roots rappor_eps_1_2_4_mga-a, rappor_eps_1_2_4_apa; the higher-epsilon study
#             without epsilon 6, which the fixed f = 0.5 and h = 2 cannot reach), the same two steps
#             -> results/rappor_eps_1_2_4_threshold_study, results/rappor_eps_1_2_4_mse_threshold_study (+ .tar.gz)
#
#   bash scripts/frequency_oracles/run_rappor_study.sh              # all parts, foreground; run again to continue
#   bash scripts/frequency_oracles/run_rappor_study.sh params       # table and validation only (CPU, about a minute)
#   VARIANT=F5 bash scripts/frequency_oracles/run_rappor_study.sh main
#
# Env: VARIANT (target-block estimator of the four features: F4 default, F5, F6, F7; another variant than F4 writes
#      to results/rappor_<variant>_... and simulates the same reports), FOLDS (cross-fitted features, default 0),
#      and, passed on, PY, GPUS (default "2"), JOBS, SHARDS, PROC, SKIP_TESTS=1.
# FIAD and Diffstats are not defined on Bloom-filter RAPPOR reports: the runs are scored against no removal and
# perfect removal only.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
CONDA_BASE=${CONDA_BASE:-/home/boby/miniconda3}
export PY=${PY:-$CONDA_BASE/envs/attacker-detector/bin/python}
export GPUS=${GPUS-2}
VARIANT=${VARIANT:-F4}
case $VARIANT in F4|F5|F6|F7) ;; *) echo "VARIANT must be F4, F5, F6 or F7"; exit 1 ;; esac
TAG=rappor; [[ $VARIANT == F4 ]] || TAG=rappor_$(echo "$VARIANT" | tr '[:upper:]' '[:lower:]')
MODELS="fixed_beta__four_features_unscaled pooled_beta__four_features_unscaled"
say () { echo "[$(date '+%F %T')] $*"; }

PARTS=("$@"); (( ${#PARTS[@]} )) || PARTS=(params main high_eps)
for p in "${PARTS[@]}"; do
  case $p in params|main|high_eps) ;; *) echo "unknown part: $p (params, main, high_eps)"; exit 1 ;; esac
done

study () {   # $1 = part name, $2 = roots, $3 = threshold run directory, $4 = MSE run directory
  local T=$3 M=$4
  say "=== $1, step 1: models ($T)"
  if [[ -d $T ]]; then
    RESUME=$T bash scripts/frequency_oracles/run_threshold_scaling_study.sh plan simulate train select || { say "$1: step 1 failed"; return 1; }
  else
    ROOTS="$2" TRAINED_VARIANTS="$MODELS" NO_REUSED_MODELS=1 BASELINES="" RAPPOR_VARIANT=$VARIANT \
      RAPPOR_FOLDS=${FOLDS:-0} RUN_NAME=$(basename "$T") \
      bash scripts/frequency_oracles/run_threshold_scaling_study.sh check init plan simulate train select || { say "$1: step 1 failed"; return 1; }
  fi
  say "=== $1, step 2: MSE thresholds and scoring ($M)"
  if [[ -d $M ]]; then
    RESUME=$M bash scripts/frequency_oracles/run_mse_threshold_study.sh plan simulate select score table pack || { say "$1: step 2 failed"; return 1; }
  else
    SOURCE=$T RUN_NAME=$(basename "$M") BASELINES="" \
      bash scripts/frequency_oracles/run_mse_threshold_study.sh check init plan simulate select score table pack || { say "$1: step 2 failed"; return 1; }
  fi
  say "$1 done: $M.tar.gz"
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
      study main "rappor_mga-a rappor_apa" results/${TAG}_threshold_study results/${TAG}_mse_threshold_study || exit 1 ;;
    high_eps)
      study high_eps "rappor_eps_1_2_4_mga-a rappor_eps_1_2_4_apa" results/${TAG}_eps_1_2_4_threshold_study \
        results/${TAG}_eps_1_2_4_mse_threshold_study || exit 1 ;;
  esac
done
say "done"
