#!/usr/bin/env bash
# OLH-User under the MSE threshold and scaling study (lab server), both attacks, in-distribution and
# cross-dataset models. The protocol no earlier study covered, so its models are trained here:
#
#   1. threshold and scaling study (scripts/frequency_oracles/run_threshold_scaling_study.sh), config
#      scripts/threshold_scaling_study/olh_user.json: roots olh_user_mga-a and olh_user_apa (OLH-User only,
#      the OLH-Server grid), no reused checkpoints; trains fixed beta and pooled beta, four unscaled features
#      (24 models); Diffstats and FIAD flagged on the held-out runs  ->  results/olh_user_threshold_study
#   2. MSE threshold study (scripts/frequency_oracles/run_mse_threshold_study.sh) on those models: MSE cut-offs, scoring of the
#      four versions (fixed / pooled beta x fixed / MSE threshold) and both baselines; the runs of step 1 are
#      linked, not simulated again  ->  results/olh_user_mse_threshold_study (+ .tar.gz)
#
#   bash scripts/frequency_oracles/run_olh_user_study.sh        # foreground; an interrupted invocation is continued by running it again
#
# Env (passed on): PY, GPUS (default "2"), JOBS, SHARDS, PROC, SKIP_TESTS=1.
# Fake OLH-User reports: each fake user's search over 1,000,000 hash seeds is drawn from its exact
# distribution (attacks.best_hash_outcomes), not hashed seed by seed.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
export GPUS=${GPUS-2}
T=results/olh_user_threshold_study
M=results/olh_user_mse_threshold_study
say () { echo "[$(date '+%F %T')] $*"; }

say "=== step 1: models ($T)"
if [[ -d $T ]]; then
  RESUME=$T bash scripts/frequency_oracles/run_threshold_scaling_study.sh plan simulate train select || { say "step 1 failed"; exit 1; }
else
  STUDY_CONFIG=scripts/threshold_scaling_study/olh_user.json RUN_NAME=$(basename $T) BASELINES="diffstats fiad" \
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
