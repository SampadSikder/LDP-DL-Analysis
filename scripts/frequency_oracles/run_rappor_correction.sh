#!/usr/bin/env bash
# Bloom-filter RAPPOR, stage 2: correction of protocol-induced co-occurrence. Five second-moment matrices per
# cohort (E1 covariance, E2 background-centred, E3 compatibility-corrected, E4 / E5 randomized retention) are
# measured on the stored stage 1 runs (method: attacker_detector/frequency_oracles/studies/rappor/correction_validation.py; mathematics
# and conclusions: docs/rappor/cooccurrence_correction.md). Nothing is trained and no
# population or attack is simulated again. CPU only, about five minutes at 10 processes; everything runs in
# the foreground and prints its progress.
#
#   bash scripts/frequency_oracles/run_rappor_correction.sh all
#
# Stages (`all` = check run figures):
#   check     unit tests of the RAPPOR code (tests/rappor)
#   smoke     a small experiment (N = 2048 and 4096, 4 replicates) -> results/<RUN_NAME>_smoke
#   run       all stored runs of results/<STAGE1_NAME>/runs (1,260 with the stage 1 defaults) -> results/<RUN_NAME>
#   figures   eight figures, PNG and PDF -> results/figures/frequency_oracle/<RUN_NAME>
#
# Needs the stage 1 runs: bash scripts/frequency_oracles/run_rappor_validation.sh run
# Env: PY (Python of the project's Miniconda environment; found automatically), RUN_NAME (default
#      rappor_correction), STAGE1_NAME (default rappor_validation), PROCESSES (default 4),
#      ARGS (further flags of the validation, e.g. ARGS="--retention-draws 40 --seed 7").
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

RUN_NAME=${RUN_NAME:-rappor_correction}
STAGE1_DIR=results/${STAGE1_NAME:-rappor_validation}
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
(( ${#STAGES[@]} )) || { sed -n '2,21p' "$0"; exit 1; }
[[ ${STAGES[0]} == all ]] && STAGES=(check run figures)

for stage in "${STAGES[@]}"; do
  say "=== stage $stage (python $PY)"
  case $stage in
    check)   "$PY" -m unittest discover -s tests/rappor -t . || exit 1 ;;
    smoke)   stored || exit 1
             # shellcheck disable=SC2086
             "$PY" -m attacker_detector.frequency_oracles.studies.rappor.correction_validation --runs "$STAGE1_DIR/runs" \
               --output "${RUN_DIR}_smoke" --n 2048 4096 --experiments 4 --retention-draws 3 \
               --retention-replicates 1 --processes "$PROCESSES" ${ARGS:-} || exit 1 ;;
    run)     stored || exit 1
             # shellcheck disable=SC2086
             "$PY" -m attacker_detector.frequency_oracles.studies.rappor.correction_validation --runs "$STAGE1_DIR/runs" \
               --output "$RUN_DIR" --processes "$PROCESSES" ${ARGS:-} || exit 1 ;;
    figures) "$PY" scripts/plots/make_rappor_correction_figures.py "$RUN_DIR" "$FIG_DIR" || exit 1 ;;
    *)       echo "unknown stage: $stage" >&2; exit 1 ;;
  esac
done
say "done: ${STAGES[*]} (report: $RUN_DIR/validation_report.md, smoke: ${RUN_DIR}_smoke, figures: $FIG_DIR)"
