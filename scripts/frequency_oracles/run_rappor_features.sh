#!/usr/bin/env bash
# Bloom-filter RAPPOR, stage 3: seven ways to select candidates and estimate the target block (F1 to F7), compared
# before any classifier is trained (method: attacker_detector/frequency_oracles/generation/rappor_features.py and
# attacker_detector/frequency_oracles/studies/rappor/feature_comparison.py; conclusions:
# docs/rappor/feature_comparison.md). Reads the stored stage 1 runs; nothing is trained and
# no attack is changed. CPU only, about two minutes at 10 processes; everything runs in the foreground and
# prints its progress.
#
#   bash scripts/frequency_oracles/run_rappor_features.sh all
#
# Stages (`all` = check large run figures):
#   check     unit tests of the RAPPOR code (tests/rappor)
#   smoke     a small experiment (N = 2048 and 8192, 4 replicates) -> results/<RUN_NAME>_smoke
#   large     further populations at N = 16384 and 32768, attacker fraction 0.05, with the unchanged stage 1
#             generator -> results/<LARGE_NAME> (about 280 MB; skipped when it is already there)
#   run       all stored runs of results/<STAGE1_NAME>/runs and results/<LARGE_NAME>/runs -> results/<RUN_NAME>
#   figures   eight figures, PNG -> results/figures/frequency_oracle/<RUN_NAME>
#
# Needs the stage 1 runs: bash scripts/frequency_oracles/run_rappor_validation.sh run
# Env: PY (Python of the project's Miniconda environment; found automatically), RUN_NAME (default
#      rappor_feature_comparison), STAGE1_NAME (default rappor_validation), LARGE_NAME (default
#      rappor_validation_large_n), PROCESSES (default 4), ARGS (further flags of the comparison, e.g.
#      ARGS="--folds 10 --item-candidates 32").
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1

if [[ -z ${PY:-} ]]; then
  for candidate in "${CONDA_BASE:-/home/boby/miniconda3}/envs/attacker-detector/bin/python" \
                   "$HOME/miniconda3/envs/attacker-detector/bin/python" \
                   "$HOME/miniconda3/envs/ldp-attacker-detector/bin/python"; do
    [[ -x $candidate ]] && { PY=$candidate; break; }
  done
fi
[[ -n ${PY:-} && -x $PY ]] || { echo "No project Miniconda environment found; set PY to its python." >&2; exit 1; }

RUN_NAME=${RUN_NAME:-rappor_feature_comparison}
STAGE1_DIR=results/${STAGE1_NAME:-rappor_validation}
LARGE_DIR=results/${LARGE_NAME:-rappor_validation_large_n}
RUN_DIR=results/$RUN_NAME
FIG_DIR=results/figures/frequency_oracle/$RUN_NAME
PROCESSES=${PROCESSES:-4}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/mpl_$USER} PYTHONDONTWRITEBYTECODE=1
say () { echo "[$(date '+%F %T')] $*"; }
stored () {
  [[ -f $STAGE1_DIR/settings.json && -d $STAGE1_DIR/runs ]] && return 0
  echo "No stored runs in $STAGE1_DIR; first: bash scripts/frequency_oracles/run_rappor_validation.sh run" >&2
  return 1
}

STAGES=("$@")
(( ${#STAGES[@]} )) || { sed -n '2,24p' "$0"; exit 1; }
[[ ${STAGES[0]} == all ]] && STAGES=(check large run figures)

for stage in "${STAGES[@]}"; do
  say "=== stage $stage (python $PY)"
  case $stage in
    check)   "$PY" -m unittest discover -s tests/rappor -t . || exit 1 ;;
    smoke)   stored || exit 1
             # shellcheck disable=SC2086
             "$PY" -m attacker_detector.frequency_oracles.studies.rappor.feature_comparison --runs "$STAGE1_DIR/runs" \
               --output "${RUN_DIR}_smoke" --n 2048 8192 --experiments 4 --processes "$PROCESSES" \
               ${ARGS:-} || exit 1 ;;
    large)   if [[ -f $LARGE_DIR/settings.json && -d $LARGE_DIR/runs ]]; then
               say "$LARGE_DIR is already there; not simulated again"
             else
               "$PY" -m attacker_detector.frequency_oracles.studies.rappor.validation --output "$LARGE_DIR" --n 16384 32768 \
                 --ratios 0.05 --processes "$PROCESSES" || exit 1
             fi ;;
    run)     stored || exit 1
             RUNS=("$STAGE1_DIR/runs")
             [[ -d $LARGE_DIR/runs ]] && RUNS+=("$LARGE_DIR/runs")
             # shellcheck disable=SC2086
             "$PY" -m attacker_detector.frequency_oracles.studies.rappor.feature_comparison --runs "${RUNS[@]}" --output "$RUN_DIR" \
               --processes "$PROCESSES" ${ARGS:-} || exit 1 ;;
    figures) "$PY" scripts/plots/make_rappor_feature_figures.py "$RUN_DIR" "$FIG_DIR" || exit 1 ;;
    *)       echo "unknown stage: $stage" >&2; exit 1 ;;
  esac
done
say "done: ${STAGES[*]} (report: $RUN_DIR/comparison_report.md, smoke: ${RUN_DIR}_smoke, figures: $FIG_DIR)"
