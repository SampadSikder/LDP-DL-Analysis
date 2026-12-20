#!/usr/bin/env bash
# Re-simulation and cross-section study on the main one-at-a-time design (lab server). Two parts, each a
# threshold and scaling study (simulate, train) followed by an MSE threshold study (cut-offs, scoring) on it.
# Every setting is on the command lines below; no configuration file.
#
#   resim      HST-User under MGA-A and APA, OLH-Server under APA: every run of the main design simulated
#              again with the current simulator (attack apa = h_ao 2), and the models trained again:
#                fixed beta   the 9 settings at beta 0.05
#                pooled beta  all 14 settings
#                fixed eps    the 9 settings at epsilon 1 (every beta and r' there)
#              four unscaled features; Diffstats and FIAD flagged on the held-out runs
#              ->  results/hst_user_olh_server_apa_threshold_study, results/hst_user_olh_server_apa_mse_threshold_study (+ .tar.gz)
#   fixed_eps  the other attack-protocol pairs (OUE and OLH-User under both attacks, OLH-Server and HST-Server
#              under MGA-A): only the fixed-eps model is trained, on new simulations of the same design;
#              Diffstats on the held-out runs
#              ->  results/fixed_eps_threshold_study, results/fixed_eps_mse_threshold_study (+ .tar.gz)
#
# The fixed-eps model is the cross-section over epsilon: trained at epsilon 1, tested along the epsilon, beta
# and r' sweeps. Its fixed threshold is probability 0.5; its MSE threshold is calibrated on validation runs of
# its own 9 training settings. The cross-section over beta is the fixed-beta model (trained at beta 0.05).
#
#   bash scripts/frequency_oracles/run_cross_section_study.sh              # both parts, foreground; run again to continue
#   bash scripts/frequency_oracles/run_cross_section_study.sh resim        # one part
#   bash scripts/frequency_oracles/run_cross_section_study.sh fixed_eps
#
# Env (passed on): PY, GPUS (default "2"), JOBS, SHARDS (default 8), PROC, SKIP_TESTS=1.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
export GPUS=${GPUS-2}
say () { echo "[$(date '+%F %T')] $*"; }
FB=fixed_beta__four_features_unscaled
PB=pooled_beta__four_features_unscaled
FE=fixed_eps__four_features_unscaled

part () {   # $1 = name of the run pair, $2 = baselines, $3 = roots, $4 = protocols per root, $5 = variants
  local T=results/$1_threshold_study M=results/$1_mse_threshold_study
  say "=== $1, step 1: simulation and models ($T)"
  if [[ -d $T ]]; then
    RESUME=$T bash scripts/frequency_oracles/run_threshold_scaling_study.sh plan simulate train select || { say "$1: step 1 failed"; return 1; }
  else
    RUN_NAME=$(basename "$T") BASELINES=$2 ROOTS=$3 PROTOCOLS=$4 TRAINED_VARIANTS=$5 NO_REUSED_MODELS=1 \
      bash scripts/frequency_oracles/run_threshold_scaling_study.sh check init plan simulate train select || { say "$1: step 1 failed"; return 1; }
  fi
  say "=== $1, step 2: MSE thresholds and scoring ($M)"
  if [[ -d $M ]]; then
    RESUME=$M bash scripts/frequency_oracles/run_mse_threshold_study.sh plan simulate select score table pack || { say "$1: step 2 failed"; return 1; }
  else
    SOURCE=$T RUN_NAME=$(basename "$M") BASELINES=$2 \
      bash scripts/frequency_oracles/run_mse_threshold_study.sh check init plan simulate select score table pack || { say "$1: step 2 failed"; return 1; }
  fi
  say "done: $M.tar.gz"
}

PARTS=("$@"); (( ${#PARTS[@]} )) || PARTS=(resim fixed_eps)
for p in "${PARTS[@]}"; do
  case $p in
    resim)
      part hst_user_olh_server_apa "diffstats fiad" "oat_v3_n500k oat_apa_n500k" \
        "oat_v3_n500k=HST_User oat_apa_n500k=HST_User,OLH_Server" "$FB $PB $FE" || exit 1 ;;
    fixed_eps)
      part fixed_eps "diffstats" "oat_v3_n500k oat_apa_n500k olh_user_mga-a olh_user_apa" \
        "oat_v3_n500k=OUE,OLH_Server,HST_Server oat_apa_n500k=OUE" "$FE" || exit 1 ;;
    *) echo "unknown part: $p (resim, fixed_eps)"; exit 1 ;;
  esac
done
