#!/usr/bin/env bash
# Bloom-filter RAPPOR, stage 1: mechanism, theoretical distributions and the Bloom-filter RAPPOR adaptations of
# MGA-A and APA, validated on synthetic populations (method: attacker_detector/frequency_oracles/studies/rappor/validation.py;
# mathematics: docs/rappor/mechanism_and_attacks.md). Nothing is trained. CPU only, about
# one minute; everything runs in the foreground and prints its progress.
#
#   bash scripts/frequency_oracles/run_rappor_validation.sh all
#
# Stages (`all` = check run figures):
#   check     unit tests of the RAPPOR code and the regression tests of OUE / OLH / HST (tests/rappor)
#   run       180 populations (uniform and Zipf 1.1; N = 2048, 4096, 8192; 30 replicates), each with its
#             genuine-only run and the MGA-A and APA runs at beta = 0.05, 0.10, 0.20 -> results/<RUN_NAME>
#   figures   five figures, PNG and PDF -> results/figures/frequency_oracle/<RUN_NAME>
#
# Env: PY (Python of the project's Miniconda environment; found automatically), RUN_NAME (default
#      rappor_validation), PROCESSES (default 4), SAVE_RUNS (all | first | none; default all, about 200 MB),
#      ARGS (further flags of the validation, e.g. ARGS="--bloom-bits 256 --hashes 4 --seed 7").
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

RUN_NAME=${RUN_NAME:-rappor_validation}
RUN_DIR=results/$RUN_NAME
FIG_DIR=results/figures/frequency_oracle/$RUN_NAME
PROCESSES=${PROCESSES:-4}
SAVE_RUNS=${SAVE_RUNS:-all}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/mpl_$USER} PYTHONDONTWRITEBYTECODE=1
say () { echo "[$(date '+%F %T')] $*"; }

STAGES=("$@")
(( ${#STAGES[@]} )) || { sed -n '2,19p' "$0"; exit 1; }
[[ ${STAGES[0]} == all ]] && STAGES=(check run figures)

for stage in "${STAGES[@]}"; do
  say "=== stage $stage (python $PY)"
  case $stage in
    check)   "$PY" -m unittest discover -s tests/rappor -t . || exit 1 ;;
    run)     # shellcheck disable=SC2086
             "$PY" -m attacker_detector.frequency_oracles.studies.rappor.validation --output "$RUN_DIR" --processes "$PROCESSES" \
               --save-runs "$SAVE_RUNS" ${ARGS:-} || exit 1 ;;
    figures) "$PY" scripts/plots/make_rappor_validation_figures.py "$RUN_DIR" "$FIG_DIR" || exit 1 ;;
    *)       echo "unknown stage: $stage" >&2; exit 1 ;;
  esac
done
say "done: $RUN_DIR/validation_report.md, $FIG_DIR"
