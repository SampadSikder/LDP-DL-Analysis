# Studies of the frequency oracles

One folder per study. A driver is run as a module (`python -m attacker_detector.frequency_oracles.studies.<study>.study <stage> --run-dir ...`);
the launchers in `scripts/frequency_oracles/` run the stages in order.

| Folder | Files | What it does | Launcher |
|---|---|---|---|
| `threshold_scaling/` | `study.py`, `table.py` | Simulates every run of a design once, trains the fixed-share and pooled-share models, selects utility thresholds, scores every model on the same held-out users | `run_threshold_scaling_study.sh` |
| `mse_threshold/` | `study.py`, `table.py` | Threshold of the models above chosen on the target-item MSE; scoring at every frozen threshold | `run_mse_threshold_study.sh` |
| `high_beta_sweep/` | `study.py` | Finished pooled models scored at higher attacker shares | `run_high_beta_study.sh` |
| `cross_section_high_eps/` | `study.py` | Cross-section models scored on the higher-ε held-out runs | `run_cross_section_high_eps.sh` |
| `mlp_baseline/` | `study.py` | MLP baseline: an MLP next to every FT-Transformer of the `baseline/` figures, with the same features, training rows, thresholds and held-out users | `run_mlp_baseline.sh` |
| `feature_analysis/` | `study.py` | Correlation, XGBoost and FT-Transformer importance of the candidate features | `run_feature_analysis.sh` |
| `rappor/` | `validation.py`, `correction_validation.py`, `feature_comparison.py`, `epsilon_validation.py` | Bloom-filter RAPPOR (own README) | `run_rappor_*.sh` |

The first two studies cover every protocol through data roots (`study.KNOWN_ROOTS`): the main sweeps, OLH-User,
higher ε and Bloom-filter RAPPOR. Run designs are in `scripts/threshold_scaling_study/reference/designs/<root>/`.
Dependencies go one way: protocols, generation, baselines and analysis are imported by the studies, never the
reverse.
