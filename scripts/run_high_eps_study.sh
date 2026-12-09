#!/usr/bin/env bash
# Higher-epsilon models under the MSE threshold study (lab server): the main models were trained at epsilon <= 1, so a
# fixed-beta model is trained here at beta 0.05 on epsilon 1.0 ... 3.0 (the earlier higheps roots, redone with the four
# unscaled features and the MSE threshold, and with OLH-User).
#
#   roots (scripts/threshold_scaling_study/high_eps.json; designs in reference/designs/<root>/), each attack:
#     oat_higheps_*   beta 0.05: epsilon 1.0, 1.5, 2.0, 2.5, 3.0 at r' 4 (two training runs per point)
#   protocols: OUE, HST-User, OLH-User, OLH-Server, HST-Server (HST-Server under MGA-A only); datasets zipf, emoji, fire
#
#   1. threshold and scaling study: simulate every training / validation / calibration / held-out run (675), train
#      the fixed-beta four-feature unscaled model of every root, protocol, dataset and kind (54 models); Diffstats
#      and FIAD flagged on the held-out runs (135)  ->  results/high_eps_threshold_study
#   2. MSE threshold study on those models: MSE cut-off calibrated at beta 0.05, scoring of fixed threshold and MSE
#      threshold with both baselines; the runs of step 1 are linked  ->  results/high_eps_mse_threshold_study (+ .tar.gz)
#   No pooled-beta model: every run is at beta 0.05. The pooled model of the main study is scored at the same
#   epsilon points by scripts/run_high_beta_study.sh.
#
#   bash scripts/run_high_eps_study.sh     # foreground; run it again to continue an interrupted invocation
#
# Env (passed on): PY, GPUS (default "2"), JOBS, SHARDS (default 8), PROC, SKIP_TESTS=1. Independent of
# scripts/run_olh_user_study.sh and scripts/run_high_beta_study.sh: all three can run at the same time.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export GPUS=${GPUS-2}
T=results/high_eps_threshold_study
M=results/high_eps_mse_threshold_study
say () { echo "[$(date '+%F %T')] $*"; }

say "=== step 1: models ($T)"
if [[ -d $T ]]; then
  RESUME=$T bash scripts/run_threshold_scaling_study.sh plan simulate train select || { say "step 1 failed"; exit 1; }
else
  STUDY_CONFIG=scripts/threshold_scaling_study/high_eps.json RUN_NAME=$(basename $T) BASELINES="diffstats fiad" \
    bash scripts/run_threshold_scaling_study.sh check init plan simulate train select || { say "step 1 failed"; exit 1; }
fi

say "=== step 2: MSE thresholds and scoring ($M)"
if [[ -d $M ]]; then
  RESUME=$M bash scripts/run_mse_threshold_study.sh plan simulate select score table pack || { say "step 2 failed"; exit 1; }
else
  SOURCE=$T RUN_NAME=$(basename $M) BASELINES="diffstats fiad" \
    bash scripts/run_mse_threshold_study.sh check init plan simulate select score table pack || { say "step 2 failed"; exit 1; }
fi
say "done: $M.tar.gz"
