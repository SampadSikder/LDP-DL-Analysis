#!/usr/bin/env bash
# Higher-epsilon study (lab server): the MSE threshold study at epsilon 1, 2, 4, 6. The main models were trained at
# epsilon <= 1, so both models are trained here on the higher-epsilon design.
#
#   roots (scripts/threshold_scaling_study/high_eps.json; designs in reference/designs/<root>/), each attack:
#     oat_eps_1_2_4_6_*   epsilon 1, 2, 4, 6 at beta 0.05, r' 4; and, as in the main design, beta 0.01 ... 0.20 and
#                         r' 2 ... 8 at epsilon 1 (12 settings), so the pooled-beta model has every beta to train on
#   protocols: OUE, HST-User, OLH-User, OLH-Server, HST-Server (HST-Server under MGA-A only); datasets zipf, emoji, fire
#   versions: fixed beta and pooled beta, four unscaled features, each at its fixed threshold and at its MSE threshold
#             (fixed beta: validation runs at beta 0.05; pooled beta: validation runs of every training setting).
#             No three-feature or scaled model is trained; the IGR-threshold rules are not reported.
#
#   1. threshold and scaling study: simulate every training / validation / calibration / held-out run (1377), train
#      the two models of every root, protocol, dataset and kind (108 models); Diffstats flagged on every held-out
#      run (324), FIAD on the held-out runs of the epsilon sweep only (108; baselines_only_at in high_eps.json)
#      ->  results/eps_1_2_4_6_threshold_study
#   2. MSE threshold study on those models: MSE cut-offs, scoring of fixed threshold and MSE threshold with both
#      baselines; the runs of step 1 are linked  ->  results/eps_1_2_4_6_mse_threshold_study (+ .tar.gz)
#
#   bash scripts/frequency_oracles/run_high_eps_study.sh     # foreground; run it again to continue an interrupted invocation
#
# Env (passed on): PY, GPUS (default "2"), JOBS, SHARDS (default 8), PROC, SKIP_TESTS=1. Independent of
# scripts/frequency_oracles/run_olh_user_study.sh and scripts/frequency_oracles/run_high_beta_study.sh.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
export GPUS=${GPUS-2}
T=results/eps_1_2_4_6_threshold_study
M=results/eps_1_2_4_6_mse_threshold_study
say () { echo "[$(date '+%F %T')] $*"; }

say "=== step 1: models ($T)"
if [[ -d $T ]]; then
  RESUME=$T bash scripts/frequency_oracles/run_threshold_scaling_study.sh plan simulate train select || { say "step 1 failed"; exit 1; }
else
  STUDY_CONFIG=scripts/threshold_scaling_study/high_eps.json RUN_NAME=$(basename $T) BASELINES="diffstats fiad" \
    bash scripts/frequency_oracles/run_threshold_scaling_study.sh check init plan simulate train select || { say "step 1 failed"; exit 1; }
fi

say "=== step 2: MSE thresholds and scoring ($M)"
if [[ -d $M ]]; then
  RESUME=$M bash scripts/frequency_oracles/run_mse_threshold_study.sh plan simulate select score table pack || { say "step 2 failed"; exit 1; }
else
  SOURCE=$T RUN_NAME=$(basename $M) BASELINES="diffstats fiad" \
    bash scripts/frequency_oracles/run_mse_threshold_study.sh check init plan simulate select score table pack || { say "step 2 failed"; exit 1; }
fi
say "done: $M.tar.gz"
