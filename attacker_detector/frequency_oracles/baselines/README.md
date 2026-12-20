# Baseline detectors of the frequency oracles

| File | Contents |
|---|---|
| `fiad.py` | FIAD (frequent itemset mining), ported from MDPA_LDP; users are cut into mining chunks in a seeded random order |
| `diffstats.py` | Diffstats (count histogram against the binomial reference), ported from MDPA_LDP |
| `runner.py` | `BASELINES` (name to detector on a support matrix), `plan_runs`, `run_baselines`: both detectors on a fresh simulation of every run of a dataset's design (`main.py --baseline fiad diffstats`) |

Both work on a whole run's (n, d) support matrix of OUE, OLH or HST. They read every protocol constant from
`protocols/theory.py`. Launcher: `scripts/frequency_oracles/run_baselines.sh`. The threshold and MSE studies flag
them on held-out runs (`--baselines`).
