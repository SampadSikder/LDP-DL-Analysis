#!/usr/bin/env bash
# Cross-section models at higher epsilon (lab server; method: attacker_detector/frequency_oracles/studies/cross_section_high_eps/study.py).
# The model trained at epsilon 1 only, the model trained at beta 0.05 only (epsilon <= 1) and, as reference, the
# pooled model, each at its frozen thresholds, scored on the held-out runs of the higher-epsilon study
# (results/eps_1_2_4_6_mse_threshold_study: epsilon 1, 2, 4, 6 at beta 0.05, r' 4, plus its beta and r' sweeps at
# epsilon 1; Diffstats and FIAD flags stored with the runs). Nothing is simulated or trained: minutes on one GPU.
#
# Sources (every one that exists is used; the others are skipped with a note):
#   results/mse_threshold_study                       main run: OUE, HST-User, OLH-Server, HST-Server
#   results/olh_user_mse_threshold_study              OLH-User
#   results/hst_user_olh_server_apa_mse_threshold_study   re-simulation: HST-User (both attacks), OLH-Server (APA)
#   results/fixed_eps_mse_threshold_study             the epsilon-1 model of the other pairs
#
#   bash scripts/frequency_oracles/run_cross_section_high_eps.sh     # foreground; run again to continue (finished cells are skipped)
#   -> results/cross_section_high_eps (+ .tar.gz)
#
# Env: PY, GPUS (default "2"), JOBS (default 4), RUN_NAME (default cross_section_high_eps), HELDOUT,
#      SOURCE_DIRS (the source run directories instead of the four above; a new source needs a new RUN_NAME, the
#      sources of a run directory are fixed at init), e.g. the exact-FIAD re-simulation:
#   RUN_NAME=cross_section_high_eps_resim_oue SOURCE_DIRS=results/oue_olh_server_resim_mse_threshold_study \
#     bash scripts/frequency_oracles/run_cross_section_high_eps.sh
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
CONDA_BASE=${CONDA_BASE:-/home/boby/miniconda3}
PY=${PY:-$CONDA_BASE/envs/attacker-detector/bin/python}
GPUS=${GPUS-2}
JOBS=${JOBS:-4}
GPU_LIST=($GPUS)
RUN_DIR=results/${RUN_NAME:-cross_section_high_eps}
HELDOUT=${HELDOUT:-results/eps_1_2_4_6_mse_threshold_study}
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/mpl_$USER} PYTHONDONTWRITEBYTECODE=1
say () { echo "[$(date '+%F %T')] $*"; }
study () { "$PY" -m attacker_detector.frequency_oracles.studies.cross_section_high_eps.study "$@" --run-dir "$RUN_DIR"; }

SOURCES=()
for s in ${SOURCE_DIRS:-results/mse_threshold_study results/olh_user_mse_threshold_study \
         results/hst_user_olh_server_apa_mse_threshold_study results/fixed_eps_mse_threshold_study}; do
  if [[ -f $s/study_config.json ]]; then SOURCES+=("$s"); else say "source $s not there, skipped"; fi
done
(( ${#SOURCES[@]} )) || { say "no source run directory found"; exit 1; }

if [[ ! -f $RUN_DIR/study_config.json ]]; then
  study init --heldout "$HELDOUT" --sources "${SOURCES[@]}" || exit 1
fi
say "score: $JOBS processes on GPU(s) '${GPU_LIST[*]:-cpu}' (logs: $RUN_DIR/logs/score_shard*.log)"
pids=(); bad=0
for (( i = 0; i < JOBS; i++ )); do
  CUDA_VISIBLE_DEVICES=${GPU_LIST[$(( i % (${#GPU_LIST[@]} > 0 ? ${#GPU_LIST[@]} : 1) ))]:-} \
    study score --shard "$i" --num-shards "$JOBS" > "$RUN_DIR/logs/score_shard$i.log" 2>&1 &
  pids+=($!)
done
for i in "${!pids[@]}"; do
  wait "${pids[$i]}" || { bad=1; say "  score shard $i had failures -- grep -A8 FAILED $RUN_DIR/logs/score_shard$i.log"; }
done
study table || say "table: some cells are missing (see the logs); run the script again"
tar czf "$RUN_DIR.tar.gz.tmp" -C results "$(basename "$RUN_DIR")" && mv "$RUN_DIR.tar.gz.tmp" "$RUN_DIR.tar.gz"
say "pack: $RUN_DIR.tar.gz -- on your machine: scp <server>:$(pwd)/$RUN_DIR.tar.gz results/ && tar xzf results/$(basename "$RUN_DIR").tar.gz -C results"
(( bad )) && exit 1
exit 0
