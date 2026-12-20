#!/usr/bin/env bash
# The experiments the MSE threshold and scaling study figures still lack (lab server). One part per gap of
# results/figures/frequency_oracle/mse_threshold_scaling_study/tables/missing_experiments.csv; each part runs only
# what is missing, in the foreground, and is continued by running it again (finished runs, models and cells are
# skipped). Nothing that is finished is simulated, trained or scored again.
#
#   bash scripts/frequency_oracles/run_mse_study_missing.sh olh_user        # needed
#   bash scripts/frequency_oracles/run_mse_study_missing.sh fiad_r8         # needed
#   bash scripts/frequency_oracles/run_mse_study_missing.sh high_beta       # needed (OLH-User is simulated there but not scored yet)
#   bash scripts/frequency_oracles/run_mse_study_missing.sh high_eps_fiad   # optional
#   bash scripts/frequency_oracles/run_mse_study_missing.sh exact_fiad      # optional, long
#   bash scripts/frequency_oracles/run_mse_study_missing.sh resim_high_eps  # after exact_fiad of an earlier version (no step 3)
#
#   olh_user       The OLH-User fixed-beta and pooled-beta checkpoints (results/olh_user_threshold_study) are gone, so
#                  those models could not be scored at epsilon 2, 4, 6. Trains them again on the same design and
#                  seeds (scripts/frequency_oracles/run_olh_user_study.sh; Diffstats and FIAD flagged on the held-out runs, FIAD with
#                  shuffled mining chunks, which also corrects its r' = 8 rows), then scores them on the
#                  higher-epsilon held-out runs (scripts/frequency_oracles/run_cross_section_high_eps.sh: only the cells that failed).
#                  The earlier OLH-User MSE run, whose thresholds belong to the lost checkpoints, is moved to
#                  results/archive/olh_user_earlier_models/ first (not deleted).
#                  -> results/olh_user_mse_threshold_study.tar.gz, results/cross_section_high_eps.tar.gz
#   fiad_r8        FIAD of the main run at r' = 8 was flagged before its mining chunks were shuffled (it flags about
#                  30 % of all users on OUE). Runs FIAD again on those held-out runs only (21 runs, CPU), into a
#                  folder of its own; the earlier files stay as they are.
#                  -> results/threshold_and_scaling_study_baseline_runs_shuffled.tar.gz
#   high_beta      The higher-beta sweep (scripts/frequency_oracles/run_high_beta_study.sh; about 35 h at SHARDS=8 because of FIAD).
#                  Finished runs and cells are skipped: OLH-User, whose held-out runs were simulated before its
#                  models existed, is only scored (GPU, short; needs results/olh_user_mse_threshold_study of olh_user).
#                  -> results/high_beta_sweep.tar.gz
#   high_eps_fiad  FIAD on the beta and r' sweeps of the higher-epsilon design (it was flagged on the epsilon sweep
#                  only): the 216 held-out runs whose stored run does not carry FIAD, CPU.
#                  -> results/eps_1_2_4_6_threshold_study_baseline_runs.tar.gz
#   exact_fiad     OUE (both attacks) and OLH-Server (MGA-A): a second simulation of a run draws other perturbation
#                  noise, so FIAD flagged later is not on the models' exact held-out runs (Diffstats on two
#                  simulations differs by 0.002 to 0.006 in F1 per run). This part simulates the design again with
#                  FIAD flagged at simulation time and trains the three models on those runs, as was done for
#                  HST-User (scripts/frequency_oracles/run_cross_section_study.sh resim).
#                  Step 3 scores these models on the higher-epsilon held-out runs, as for the other pairs.
#                  -> results/oue_olh_server_resim_mse_threshold_study.tar.gz, results/cross_section_high_eps_resim_oue.tar.gz
#   resim_high_eps step 3 of exact_fiad alone (GPU, minutes) -> results/cross_section_high_eps_resim_oue.tar.gz
#
# After a part: copy its tarball(s) to results/ on your machine, unpack with `tar xzf <file> -C results`, and run
# `python scripts/plots/make_mse_study_figures.py`.
#
# Env (passed on): PY, GPUS (default "2"), JOBS, SHARDS (default 8), PROC, SKIP_TESTS=1.
set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
export GPUS=${GPUS-2}
say () { echo "[$(date '+%F %T')] $*"; }
pack () {   # $1 = tarball, $2... = paths under results/
  local out=$1; shift
  tar czf "$out.tmp" -C results "$@" && mv "$out.tmp" "$out" || return 1
  say "pack: $out ($(du -h "$out" | cut -f1)) -- on your machine: scp <server>:$(pwd)/$out results/ && tar xzf $out -C results"
}
FB=fixed_beta__four_features_unscaled
PB=pooled_beta__four_features_unscaled
FE=fixed_eps__four_features_unscaled

(( $# )) || { sed -n '2,12p' "$0"; exit 1; }
for p in "$@"; do
  case $p in
    olh_user)
      T=results/olh_user_threshold_study; M=results/olh_user_mse_threshold_study; OLD=results/archive/olh_user_earlier_models
      if [[ ! -f $T/study_config.json && -d $M ]]; then
        say "olh_user: $T is gone; moving the MSE run of the lost checkpoints to $OLD (kept, not deleted)"
        mkdir -p "$OLD" || exit 1
        [[ -e $OLD/$(basename "$M") ]] && { say "olh_user: $OLD/$(basename "$M") already exists; move it away first"; exit 1; }
        mv "$M" "$OLD/" || exit 1
        [[ -f $M.tar.gz ]] && mv "$M.tar.gz" "$OLD/"
      fi
      bash scripts/frequency_oracles/run_olh_user_study.sh || { say "olh_user: the OLH-User study did not finish; run this part again"; exit 1; }
      bash scripts/frequency_oracles/run_cross_section_high_eps.sh || { say "olh_user: some cells failed at epsilon 1, 2, 4, 6; see the logs"; exit 1; }
      say "olh_user: done -- copy $M.tar.gz and results/cross_section_high_eps.tar.gz" ;;
    fiad_r8)
      # the main run: MAIN_RUN, else results/threshold_and_scaling_study, else its timestamped name of the server
      T=${MAIN_RUN:-}
      if [[ -z $T ]]; then
        for c in results/threshold_and_scaling_study results/threshold_and_scaling_study_20*; do
          [[ -f $c/study_config.json ]] && { T=$c; break; }
        done
      fi
      [[ -n $T && -f $T/study_config.json ]] || { say "fiad_r8: main run not found (results/threshold_and_scaling_study*); give MAIN_RUN=<run directory>"; exit 1; }
      say "fiad_r8: main run $T"
      RESUME=$T FIAD_SPLITS=8 FIAD_METHODS=fiad FIAD_DIR=baseline_runs_shuffled \
        bash scripts/frequency_oracles/run_threshold_scaling_study.sh fiad || { say "fiad_r8: some runs failed; run this part again"; exit 1; }
      # packed under the name the figures read (results/threshold_and_scaling_study/), whatever the name here
      out=results/threshold_and_scaling_study_baseline_runs_shuffled.tar.gz
      tar czf "$out.tmp" -C "$T" --transform 's,^,threshold_and_scaling_study/,' baseline_runs_shuffled && mv "$out.tmp" "$out" \
        || { say "fiad_r8: pack failed"; exit 1; }
      say "pack: $out ($(du -h "$out" | cut -f1)) -- on your machine: scp <server>:$(pwd)/$out results/ && tar xzf $out -C results" ;;
    high_beta)   # finished runs and cells are skipped: a sweep simulated before a root's models existed is only scored
      bash scripts/frequency_oracles/run_high_beta_study.sh || { say "high_beta: the sweep did not finish; run this part again"; exit 1; }
      say "high_beta: done -- copy results/high_beta_sweep.tar.gz" ;;
    high_eps_fiad)
      T=results/eps_1_2_4_6_threshold_study
      [[ -f $T/study_config.json ]] || { say "high_eps_fiad: $T is not on this machine"; exit 1; }
      RESUME=$T FIAD_METHODS=fiad FIAD_ONLY_MISSING=1 \
        bash scripts/frequency_oracles/run_threshold_scaling_study.sh fiad || { say "high_eps_fiad: some runs failed; run this part again"; exit 1; }
      pack results/eps_1_2_4_6_threshold_study_baseline_runs.tar.gz eps_1_2_4_6_threshold_study/baseline_runs ;;
    exact_fiad)
      T=results/oue_olh_server_resim_threshold_study; M=results/oue_olh_server_resim_mse_threshold_study
      say "=== exact_fiad, step 1: simulation with FIAD and models ($T)"
      if [[ -d $T ]]; then
        RESUME=$T bash scripts/frequency_oracles/run_threshold_scaling_study.sh plan simulate train select || { say "exact_fiad: step 1 failed"; exit 1; }
      else
        RUN_NAME=$(basename "$T") BASELINES="diffstats fiad" ROOTS="oat_v3_n500k oat_apa_n500k" \
          PROTOCOLS="oat_v3_n500k=OUE,OLH_Server oat_apa_n500k=OUE" TRAINED_VARIANTS="$FB $PB $FE" NO_REUSED_MODELS=1 \
          bash scripts/frequency_oracles/run_threshold_scaling_study.sh check init plan simulate train select || { say "exact_fiad: step 1 failed"; exit 1; }
      fi
      say "=== exact_fiad, step 2: MSE thresholds and scoring ($M)"
      if [[ -d $M ]]; then
        RESUME=$M bash scripts/frequency_oracles/run_mse_threshold_study.sh plan simulate select score table pack || { say "exact_fiad: step 2 failed"; exit 1; }
      else
        SOURCE=$T RUN_NAME=$(basename "$M") BASELINES="diffstats fiad" \
          bash scripts/frequency_oracles/run_mse_threshold_study.sh check init plan simulate select score table pack || { say "exact_fiad: step 2 failed"; exit 1; }
      fi
      say "=== exact_fiad, step 3: these models on the higher-epsilon held-out runs"
      RUN_NAME=cross_section_high_eps_resim_oue SOURCE_DIRS=$M bash scripts/frequency_oracles/run_cross_section_high_eps.sh \
        || { say "exact_fiad: step 3 failed; run this part again (finished cells are skipped)"; exit 1; }
      say "exact_fiad: done -- copy $M.tar.gz and results/cross_section_high_eps_resim_oue.tar.gz" ;;
    resim_high_eps)   # step 3 of exact_fiad alone, for a server where steps 1 and 2 are finished
      M=results/oue_olh_server_resim_mse_threshold_study
      [[ -f $M/study_config.json ]] || { say "resim_high_eps: $M is not on this machine; run exact_fiad"; exit 1; }
      RUN_NAME=cross_section_high_eps_resim_oue SOURCE_DIRS=$M bash scripts/frequency_oracles/run_cross_section_high_eps.sh \
        || { say "resim_high_eps: some cells failed; run this part again (finished cells are skipped)"; exit 1; }
      say "resim_high_eps: done -- copy results/cross_section_high_eps_resim_oue.tar.gz" ;;
    *) echo "unknown part: $p (olh_user, fiad_r8, high_beta, high_eps_fiad, exact_fiad, resim_high_eps)"; exit 1 ;;
  esac
done
