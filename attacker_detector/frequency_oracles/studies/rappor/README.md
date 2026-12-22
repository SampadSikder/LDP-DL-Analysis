# Bloom-filter RAPPOR studies

| File | Question | Launcher (`scripts/frequency_oracles/`) | Output (`results/`) |
|---|---|---|---|
| `validation.py` | Does the mechanism follow theory; do the Bloom-filter RAPPOR adaptations of MGA-A and APA behave as designed | `run_rappor_validation.sh` | `rappor_validation/` |
| `correction_validation.py` | Which per-cohort second-moment matrix has no structure for genuine reports | `run_rappor_correction.sh` | `rappor_correction/` |
| `feature_comparison.py` | Which candidate selection and block estimate (F1 to F7) separate fake reports | `run_rappor_features.sh` | `rappor_feature_comparison/` |
| `epsilon_validation.py` | Native parameters of every experimental ε, and the mechanism validation at each | `run_rappor_study.sh params` | `rappor_epsilon_validation/` |

The detector itself is trained and scored by `studies/threshold_scaling` and `studies/mse_threshold` on the roots
`rappor_mga-a`, `rappor_apa` (ε 0.1 to 1.0) and `rappor_eps_1_2_4_mga-a`, `rappor_eps_1_2_4_apa` (ε 1, 2, 4):
`run_rappor_study.sh`.

Library code:

| File | Contents |
|---|---|
| `protocols/rappor.py` | Encoding, PRR, IRR, item support, the two attacks, `settings()` (ε to `f, p, q, h`), least-squares frequency decoder |
| `protocols/theory.py` | `rappor_params`, `rappor_epsilon`, `rappor_max_epsilon`, `rappor_irr_for_epsilon`, one-bit count distribution |
| `generation/rappor_simulate.py` | One run of the training pipeline: dataset items, cohorts, reports, fake users, the four features, per-report contributions to the target estimates |
| `generation/rappor_features.py` | Candidate selection and the four features, methods F1 to F7, cross-fitting |
| `generation/rappor_correction.py` | Compatibility mask and the second-moment matrices E1 to E5 |
| `generation/rappor_run.py` | Synthetic populations and stored runs of the three validation studies |

## Settings

- Fixed: `d = 256, B = 128, h = 2, C = 8, f = 0.5`. Per ε: `p0 = 1 / (1 + exp(ε / (2h)))`, `p1 = 1 - p0`,
  `p = (p0 - f/2) / (1 - f)`, `q = 1 - p`. Achieved ε: `h log(p1 (1 - p0) / (p0 (1 - p1)))`, recomputed from the
  native parameters and stored with the requested one.
- ε above `2h log((2 - f) / f)` = 4.394 is infeasible (ε = 6 of the higher-ε grid); nothing is clipped.
- Pilot of the three validation studies: `p = 0.25, q = 0.75, f = 0.5`, ε = 2.0433. Its results are pilot results,
  not ε = 2 results.
- Features: `block_projection, block_overlap, one_deviation, excess_share` (the order of the other oracles).
  Target block: 16 items with the largest support excess over cohorts; weights from `F5` (compatibility-corrected
  moment, default), `F4` (background-centred second moment), `F6` (marginal excess only) or `F7` (covariance).
  F4 fails on Zipf at ε = 4, F5 does not (results/figures/frequency_oracle/rappor_mse_threshold_study).
- Removal metrics: the frequency estimate is the least-squares fit of the cohorts' debiased bit rates on the
  dictionary, one additive contribution per report (`rappor.decoder`).
- Datasets: zipf, emoji and fire restricted to their first 256 items.
- FIAD and Diffstats: Li et al. do not cover RAPPOR. Both run unchanged on the item support and the one-bit count of
  the reports (`baselines/rappor_inputs.py`), on the held-out runs drawn again from their seeds
  (`scripts/frequency_oracles/run_rappor_study.sh baselines`).

Mathematical definitions, results of the validation studies and limitations are kept in `docs/rappor/` (local
documentation folder): `feature_definitions.md`, `mechanism_and_attacks.md`, `cooccurrence_correction.md`,
`feature_comparison.md`.

Tests: `python -m unittest discover -s tests/rappor -t .`
