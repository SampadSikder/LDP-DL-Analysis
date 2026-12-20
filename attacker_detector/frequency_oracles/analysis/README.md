# Utility analysis of the frequency oracles

| File | Contents |
|---|---|
| `igr.py` | Item gain ratio of a removal defence: `Support`, `RunData` (estimate after removing flagged users, IGR, MSE), `simulate` (one LDP run again from its seed), the v3 feature path of one run, FT-Transformer loading and scoring |

IGR = (sum over targets of the estimate - sum of the true frequencies) / (attacker share x target-set size).
Command line: `scripts/frequency_oracles/igr/run_igr.py` (see `scripts/frequency_oracles/igr/README.md`).
