# LDP Attacker Detection

Deep-learning detection of fake users who poison Local Differential Privacy (LDP) protocols, compared with
published defences. Two protocol families are covered:

- **Frequency oracles** (OUE, OLH, HST): a detector scores every user's report as genuine or fake.
- **Mean / variance estimation** (SR, PM): removal and recovery methods restore the server's estimate.

## Pipeline

```mermaid
flowchart TD
    DF[("datasets: zipf, emoji, fire")] --> PF
    DM[("datasets/mean_variance: taxi, income, retirement")] --> PM
    subgraph FO["Frequency oracles"]
        PF["Protocols: OUE, OLH user / server, HST user / server"] --> GF["Generation: clean and poisoned runs, per-user features"]
    end
    subgraph MV["Mean / variance"]
        PM["Protocols: SR, PM"] --> GM["Generation: clean and poisoned rounds"]
    end
    GF -- "features.npy, labels.npy, config.npy" --> MO
    GM -- "round store" --> MO
    subgraph LE["Learning"]
        MO["Models"] --> TR["Training"] --> EV["Evaluation"]
    end
    EV -- "checkpoints, thresholds, scores" --> AF["Frequency oracles: baselines FIAD and Diffstats, IGR, studies"]
    EV --> AM["Mean / variance: baselines, attack validation, comparisons"]
    AF --> OUT["Tables (csv) and figures (png)"]
    AM --> OUT
```

## Repository layout

The package is being reorganised into one module per stage of the pipeline. The frequency oracles are in place
(protocols, generation, baselines, analysis, studies); models, training and evaluation still keep their old
place and will move into a shared module.

| Path | Contents |
|---|---|
| `generate_dataset.py`, `main.py` | Command-line entry points of the frequency oracles: dataset generation, training and evaluation |
| `attacker_detector/paths.py` | Repository locations (`REPO_ROOT`, `DATASETS_DIR`, `RESULTS_DIR`) |
| `attacker_detector/frequency_oracles/config.py` | Dataset sizes and domains, default grids, training defaults, the fixed Bloom-filter RAPPOR parameters and its ε grid |
| `attacker_detector/frequency_oracles/dataset.py` | Loading a generated dataset, feature set v3, splits by LDP run |
| `attacker_detector/frequency_oracles/protocols/` | `theory.py` (every protocol constant and the theoretical genuine report), `oue.py`, `olh.py` (user and server variants), `hst.py` (user and server variants), `rappor.py` (Bloom-filter RAPPOR: encoding, PRR, IRR, attacks, ε to native parameters, frequency decoder), `common.py` (APA count quotas), `names.py` (protocol labels) |
| `attacker_detector/frequency_oracles/generation/` | `distributions.py` (item generators), `simulate.py` (one LDP run with or without poisoning), `features.py` (per-user features), `design.py` (run plan and seeds), `cli.py` (the generator behind `generate_dataset.py`), `tools/` (finalize, merge, sample, repair); Bloom-filter RAPPOR: `rappor_simulate.py` (one run of the training pipeline), `rappor_features.py` (candidate selection and the four features), `rappor_correction.py` (second-moment matrices), `rappor_run.py` (synthetic populations of the validation studies) |
| `attacker_detector/frequency_oracles/baselines/` | `fiad.py`, `diffstats.py` (published detectors), `runner.py` (both on every run of a dataset) |
| `attacker_detector/frequency_oracles/analysis/` | `igr.py` (item gain ratio of removal defences, run re-simulation) |
| `attacker_detector/frequency_oracles/studies/` | Study drivers, one folder per study (see [Studies](#studies)) |
| `attacker_detector/models/`, `training/`, `analysis/` | MLP, attention and FT-Transformer detectors; training loop; per-setting metrics |
| `attacker_detector/reference_beta.py`, `utility_threshold.py` | Training at one attacker share with a threshold selected on validation runs |
| `attacker_detector/mean_variance/` | Mean / variance benchmark (own README) |
| `scripts/frequency_oracles/` | Server launchers of the frequency oracles, dataset tools, `igr/` command line |
| `scripts/mean_variance/` | Command line and server launcher of the mean / variance benchmark |
| `scripts/plots/` | Figure builders |
| `scripts/threshold_scaling_study/reference/` | Run designs of the studies, checksums of reused checkpoints |
| `tests/` | Unit tests, one folder per suite |

`attacker_detector/wsp/` and `scripts/wsp/` are a separate add-on that is not part of the reorganisation; it
still refers to the old module paths and does not import at the moment.

## Installation

```bash
conda env create -f environment.yml
conda activate attacker-detector
```

`environment.yml` installs PyTorch from a CUDA wheel index; the file has a commented line for a CPU-only install.
Training uses a GPU when `torch.cuda.is_available()` and the CPU otherwise.

## Required datasets

Place the source data in a `datasets` folder in the project root:

- `datasets/zipf.npy`: Zipf dataset
- `datasets/emoji.npy`: Emoji dataset
- `datasets/fire.csv`: Fire dataset (must contain a `Unit_ID` column)
- `datasets/mean_variance/`: taxi, income and retirement data for the mean / variance benchmark

## Frequency oracles: dataset generation

`generate_dataset.py` simulates LDP runs with fake users and writes one row of features per user. The output
is a **directory** of `.npy` files.

```bash
# Generate with defaults
python generate_dataset.py -o output/my_dataset

# Custom grid
python generate_dataset.py -o output/custom \
    --protocols OUE OLH_Server OLH_User HST_User --attack apa \
    --epsilons 0.5 1.0 2.0 \
    --datasets zipf emoji fire \
    --ratios 0.10 0.15 0.20 \
    --experiments 5 \
    --workers 4

# One-at-a-time design with APA, 14-column features and held-out runs for testing
python generate_dataset.py -o output/oat_apa/OUE --protocols OUE \
    --design oat --attack apa --feature-set v2 --holdout-replicates 2
```

### Protocols and attacks

| Protocol label | Meaning |
|---|---|
| `OUE` | Optimized unary encoding |
| `OLH_User`, `OLH_Server` | Optimized local hashing. `OLH_User`: every user picks its own hash, so a fake user searches for a hash that maps many targets into one bucket. `OLH_Server`: the server assigns the hash, so a fake user only chooses the bucket it reports. The bare label `OLH` runs the server variant |
| `HST_User`, `HST_Server` | One signed bit against a public random vector. `HST_User`: a fake user also crafts its vector. `HST_Server`: the vector is given, so a fake user only chooses the bit |

| `--attack` | Fake users |
|---|---|
| `apa` (default) | APA assigns support-count targets from the protocol's theoretical histogram. On `OLH_Server`, S-APA greedily selects user–bucket pairs by target coverage while filling the count quotas. Some quotas may be infeasible with server-assigned hashes. |
| `mga-a` | Explicit MGA-A comparison. On `OLH_Server`, each fake user chooses a bucket with maximum target coverage without a population quota. |

`HST_Server` supports only `--attack mga-a`. Run it separately from APA experiments.
`OLH_User` simulates a search over 1,000,000 seeds. Its score rewards target coverage and penalizes
the absolute difference between bucket size and assigned support count.

### Output directory

| File | Description |
|------|-------------|
| `features.npy` | `(N, F)` float32, z-score normalized feature matrix; `F` = 16 for feature set `v1`, 14 for `v2` |
| `labels.npy` | `(N,)` float32, binary labels (0 = genuine, 1 = fake) |
| `config.npy` | `(N, 10)` object, per-row setting: `[target_set_size, attacker_ratio, protocol, splits, epsilon, dataset_type, n, experiment_id, row_in_experiment, holdout]` |
| `norm_stats.json` | Feature names, means and standard deviations used for the normalization |
| `design.json` | The run plan: design, attack, feature set, every setting with its replicates and seeds |

The `config.npy` columns are never fed to a model. `experiment_id` identifies the LDP run a row comes from,
`row_in_experiment` its position in that run, and `holdout` = 1 marks runs that training never uses (the column is
absent in older datasets).

### Generation arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--output`, `-o` | Output directory | *required* |
| `--protocols` | `OUE`, `OLH`, `OLH_User`, `OLH_Server`, `HST_User`, `HST_Server` | `OUE OLH` |
| `--epsilons` | Privacy budgets | `0.5 0.7 1.0 1.5` |
| `--datasets` | `zipf`, `emoji`, `fire` | all three |
| `--ratios` | Share of fake users | `0.10 0.15 0.20` |
| `--target-sizes` | Target set sizes | `2 4 6 8` |
| `--splits` | Number of targets each fake user supports | `2 4 6 8` |
| `--experiments` | Runs per setting | 5 |
| `--attack` | `apa`, `mga-a` | `apa` |
| `--feature-set` | `v1` (16 columns) or `v2` (14 columns) | `v1` |
| `--block-candidates` | `v2` only: number of highest-scoring items searched for the target block | 16 |
| `--design` | `grid` = full cross product; `oat` = each of ε, ratio, target size and splits swept on its own around the `--default-*` values | `grid` |
| `--default-epsilon`, `--default-ratio`, `--default-target-size`, `--default-splits` | Centre of the one-at-a-time design | |
| `--balance-attackers A` | Training runs per setting = ceil(A / (ratio · n)); overrides `--experiments` | None |
| `--holdout-replicates` | Extra runs per setting marked `holdout` = 1 | 0 |
| `--replicate-offset` | First replicate index, so a supplementary dataset (for example validation runs) never repeats a run | 0 |
| `--role` | Recorded in `design.json`; `validation` marks validation runs for `main.py --val-data` | `dataset` |
| `--full-scale` | Use the full dataset sizes | False |
| `--n`, `--domain` | Override the number of users / the domain size | None |
| `--seed` | Random seed | 42 |
| `--workers` | Outer worker processes (OUE and HST tasks) | 4 |
| `--inner-processors` | Processes inside one task (OUE perturbation, OLH hashing) | 4 |
| `--olh-parallel` | Run OLH tasks in the outer pool too, with one inner process | False |
| `--tasks-per-worker` | Tasks a worker runs before it is replaced (use 1 or 2 for very large `n`) | 50 |
| `--save-every` | Flush results to disk every N finished tasks | 20 |

OLH tasks run one after another in the main process unless `--olh-parallel` is given, because they already use
an inner process pool for hashing.

Maintenance tools for generated datasets live in `attacker_detector/frequency_oracles/generation/tools/` and run as
modules, for example `python -m attacker_detector.frequency_oracles.generation.tools.merge_datasets --help`
(`finalize_dataset`, `merge_datasets`, `sample_dataset`, `repair_metadata_zip`).

### Feature sets

| Set | Columns | Where it is built |
|---|---|---|
| `v1` | 16 | at generation (`--feature-set v1`) |
| `v2` | 14: `v1` without four k-features that are fixed functions of the user's count deviation, plus two target-block features, `block_projection` and `block_overlap`: how strongly the user supports the block of candidate items whose counts move together | at generation (`--feature-set v2`) |
| `v3` | 4: `block_projection`, `block_overlap`, `one_deviation` (each centred and scaled by median and IQR within its LDP run) and `excess_share` (observed minus binomial share of users at the same count) | at load time from a `v2` dataset (`main.py --feature-set v3`) |

### Protocol reference for detection

[Protocol formulas](attacker_detector/frequency_oracles/protocols/theory.py) determine the reference
support rate $\pi_0$ from public parameters. Here $d$ is the domain size and $g$ is the OLH bucket count.

| Protocol | Reference support rate $\pi_0$ |
|---|---|
| OUE | $(1/2 + (d-1)/(e^\epsilon+1))/d$ |
| OLH | $(p+(d-1)/g)/d$, where $p=e^\epsilon/(e^\epsilon+g-1)$ |
| HST | $1/2$ |

OLH uses $1/(e^\epsilon+g-1)$ for reporting a particular wrong bucket and $1/g$ for supporting
an unrelated item. The default bucket count is $g=\mathrm{round}(e^\epsilon)+1$.

For a report supporting $k$ items, the reference mass $p_0(k)$ comes from
$\mathrm{Binomial}(d,\pi_0)$. The run supplies the observed share $\hat p(k)$.
`excess_share` measures $\hat p(k)-p_0(k)$. For example, an observed share of 0.24
and a reference mass of 0.052 give an excess of 0.188. Changing the attacker share
can change the observation while the reference stays fixed.

The block features rank items by positive deviations from the expected support count
$n\pi_0$. They use up to 16 candidates by default and measure co-occurrence across reports.

### Domain-Invariant Scaling

Every feature is **dimensionless by construction**. Each scale-dependent quantity is divided by its
analytically known scale, derived from `(d, p, q)` alone — nothing is fitted from data. A feature
therefore means the same thing at any domain size, including one never seen during training.

| Feature | Scaling | Rationale |
|---------|---------|-----------|
| `num_ones_scaled` | ÷ `expected_ones` = `p + (d−1)q` | centres on 1.0 for any `d` |
| `one_deviation` | ÷ `σ_k` | unsigned magnitude counterpart to `num_ones_scaled`; see below |
| `k_discrepancy_scaled`, `k_observed_frequency_scaled`, `k_theoretical_frequency_scaled` | × `σ_k` | see below |
| `max_item_freq_ratio`, `mean_item_freq_ratio` | none needed | `item_frequency_ratio` is now `item_counts / (n · p_binomial)` — a ratio of two counts against an analytically-known scale, dimensionless at its source |
| `user_theoretical_deviation` | none needed | mean absolute deviation of `reported` from `p_binomial` over `domain` items — already bounded in [0, 1] |
| `support_entropy_scaled` | ÷ `log(d)` | a user reporting `k` items uniformly has entropy `log(k) ≤ log(d)`; bounds it to [0, 1] |
| `wasserstein_distance_scaled` | ÷ `σ_k` | see below |
| `freq_ratio`, `is_anomalous_k`, `overlap_anomalous_items_ratio`, `max_support_value`, `js_divergence_k` | none | already ratios, bounded, or indicator |

where `σ_k = sqrt(d · p_binomial · (1 − p_binomial))` is the standard deviation of the k-histogram.

**Why `σ_k` and not `d`.** The k-histogram is `Binomial(d, p_binomial)`, so its mass spreads over a
width of `σ_k ≈ √d` bins, not `d` bins. Per-bin probability shrinks as `1/√d`, and the typical
earth-mover distance from a point mass to that histogram is `O(σ_k)`, not `O(d)`. Dividing by `d`
overcorrects — measured across d = 296/1024/1496, `wasserstein ÷ d` left a 0.88× spread while
`÷ σ_k` leaves 0.03×.

`is_anomalous_k` flags a fixed *fraction* of distinct k-values (`TOP_DISCREPANT_FRACTION`, 10%)
rather than a fixed count. A fixed count would flag a shrinking share as `d` grows, since the number
of distinct k scales with `σ_k`.

`std_item_freq_ratio` and `overlap_anomalous_items_count` are deliberately excluded — the former still
drifts across domains even after scaling, the latter's ratio form carries the same signal, scale-free.
`theoretical_probability_k` is also dropped — identical to `k_theoretical_frequency` by construction.

Features that depend only on the user's `k` are computed once per distinct `k` and indexed per user,
rather than recomputed for every user in the experiment.

## Frequency oracles: training (`main.py`)

Train and evaluate a detector on a generated dataset directory. Supports k-fold cross-validation, early stopping
and cross-dataset generalization.

| Model (`--model`) | Description |
|-------|-------------|
| `mlp` | Multi-layer perceptron with BatchNorm and Dropout |
| `attention` | Transformer-style with per-feature embeddings and multi-head attention |
| `ft_transformer` | Feature Tokenizer + pre-norm Transformer (Gorishniy et al. 2021) with ReGLU FFN |

```bash
# Train MLP with k-fold CV + final training
python main.py -d output/my_dataset -m mlp --epochs 20 --k-folds 5 --patience 10 -o results/

# CV only (no final training)
python main.py -d output/my_dataset -m mlp --k-folds 5 --cv-only

# Standard training (no CV, no early stopping)
python main.py -d output/my_dataset -m mlp --epochs 10 --k-folds 0 --val-size 0

# Cross-dataset: train on zipf, test on emoji, with CV (HP grid search runs by default)
python main.py -d output/my_dataset -m mlp \
    --training-method cross --train-dataset zipf --test-dataset emoji --k-folds 5

# Cross-dataset with combined training types: train on zipf+emoji, test on fire
python main.py -d output/my_dataset -m mlp \
    --training-method cross --train-dataset zipf emoji --test-dataset fire --k-folds 5

# Three-way: train on zipf, test on emoji, evaluate on fire
python main.py -d output/my_dataset -m mlp \
    --training-method three-way \
    --train-dataset zipf --test-dataset emoji --eval-dataset fire

# Skip HP grid search, use --lr/--dropout directly for CV + final training
python main.py -d output/my_dataset -m mlp --k-folds 5 --no-hp-search

# One protocol, train on zipf+emoji, test on unseen fire, capped at 200k rows
python main.py -d output/my_dataset -m ft_transformer --protocol OUE \
    --training-method cross --train-dataset zipf emoji --test-dataset fire \
    --max-samples 200000 -o results/ft_transformer/OUE/train_zipf+emoji_test_fire
```

### Training pipeline

1. **Load the dataset** from its directory (features are already normalized), then optionally filter by
   `--protocol` / `--dataset` and subsample with `--max-samples`
2. **Split** into train / val / test (stratified). A one-at-a-time dataset is split by LDP run instead: train and
   validation rows come from training runs, test rows from held-out runs
3. **K-fold CV** on train+val, with a hyperparameter grid search by default (`--k-folds`, `--no-hp-search`)
4. **Final training** with early stopping on validation F1 (`--patience`), using the best configuration found by CV
5. **Test evaluation** and per-setting metrics (`sensitivity_test_results.csv`)

### Training arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--data-path`, `-d` | Dataset directory | *required* |
| `--model`, `-m` | `mlp`, `attention` or `ft_transformer` (required unless `--baseline` is given) | None |
| `--feature-set` | `stored` = the columns in `features.npy`; `v3` = the four per-run features, built from a `v2` dataset at load time | `stored` |
| `--protocol` | Keep only rows with this protocol (exact string stored in `config.npy`, e.g. `OUE`, `OLH_Server`, `HST_User`, `HST_Server`) | None (all) |
| `--dataset` | Keep only rows with this dataset type. `--training-method none` only | None (all) |
| `--max-samples` | Stratified random subsample to at most this many rows, after filtering and before the split. Ignored for one-at-a-time datasets | None (all) |
| `--train-samples`, `--test-samples` | One-at-a-time datasets: train + val rows (50/50 fake / genuine inside every setting) and headline test rows from held-out runs | 500000, 60000 |
| `--epochs`, `-e` | Max training epochs | 5 |
| `--batch-size`, `-b` | Batch size | 256 |
| `--balanced-batches` | Every training batch is half fake, half genuine | False |
| `--lr` | Learning rate (used directly when the search is skipped) | 0.001 |
| `--dropout` | Dropout rate (used directly when the search is skipped) | 0.2 |
| `--hidden-sizes` | MLP hidden layer widths, comma-separated, e.g. `--hidden-sizes 64,32,16` | pyramid rule (see below) |
| `--d-token`, `--n-heads`, `--n-layers`, `--ffn-d-multiplier`, `--attention-dropout`, `--residual-dropout` | FT-Transformer settings; each pins its axis during the search | None |
| `--test-size` | Test split ratio (only for `none` mode) | 0.2 |
| `--val-size` | Validation fraction (carved from train) | 0.15 |
| `--k-folds` | K-fold CV folds (0 skips CV) | 5 |
| `--patience` | Early stopping patience (epochs) | 10 |
| `--cv-only` | Run only k-fold CV, skip final training | False |
| `--no-hp-search` | Skip the grid search; use `--lr` / `--dropout` / `--pos-weight` directly | False |
| `--hp-lr`, `--hp-dropout` | Values to grid-search | `DEFAULT_TABULAR_HP_GRID` in `attacker_detector/frequency_oracles/config.py` |
| `--hp-d-token`, `--hp-n-heads`, `--hp-n-layers`, `--hp-ffn-d-multiplier`, `--hp-attention-dropout`, `--hp-residual-dropout` | FT-Transformer values to grid-search | `DEFAULT_FT_TRANSFORMER_GRID` in the same file |
| `--pos-weight` | Positive class weight for the BCE loss. `auto` computes `neg_count / pos_count` from the training data; or give a float | `auto` |
| `--hp-pos-weight` | `pos_weight` values to grid-search (each `auto` or a float) | None (not searched) |
| `--hp-hidden-sizes` | MLP shapes to grid-search, e.g. `--hp-hidden-sizes 256,128,64 64,32,16`, or `default` for `DEFAULT_HIDDEN_SIZE_GRID` | None (not searched) |
| `--seed` | Random seed | 42 |
| `--output-dir`, `-o` | Save model, plots and results here | None |
| `--save-predictions` | Write `test_predictions.npz` (probability, label and setting of every test row) so thresholds can be evaluated later without retraining | False |
| `--no-plot` | Skip sensitivity plots | False |

**Training at one attacker share.** `--source-beta B` trains and validates only on runs generated at attacker
share `B` and evaluates at a threshold selected on validation runs (`attacker_detector/reference_beta.py`). It
needs `--val-data` (a dataset generated with `--role validation --replicate-offset ...`), `--feature-set v3`,
`--k-folds 0` and `--output-dir`. `--threshold-reference-beta` sets the share the threshold-selection F1 stands
for (default: `--source-beta`).

### Evaluation Protocol: Per-Protocol Models, Cross-Dataset Evaluation

**Protocols are modelled separately.** Each LDP protocol perturbs reports differently, so its theoretical
prior differs, and so does the shape of an effective poisoning attack:

- **OUE** perturbs a one-hot vector over the full domain. The attacker needs no search: given ε, they can
  pick an effective threshold (how many bits to set) directly.
- **OLH** hashes the domain into a much smaller range `g = round(e^ε) + 1`, which changes the theoretical
  estimate (`p` and `q` follow from `g`, not `d`). The attacker must also search for hash
  functions that map as many target items as possible into one bucket to maximise attack potential.
- **HST** reports a single signed bit against a public random vector (`p_binomial = 1/2`), with the
  caveats described under [Feature Set](#feature-set).

These differences produce detectors that don't transfer between protocols, so one model is trained and
evaluated per protocol (`--protocol`), and results are never pooled across protocols.

**Datasets are the generalization axis.** The detector is assumed to know nothing about the true data
distribution beyond the public protocol parameters `(ε, protocol, domain)`. Every feature is built from
those alone (see [Feature Set](#feature-set)). A detector trained on one dataset should therefore infer on
another, so the main evaluation trains on some datasets and tests on a different one, within a single
protocol.

`--protocol` filters rows before any splitting and works with every `--training-method`. `--dataset`
restricts a `none` run to a single dataset.

**Cross-dataset evaluation (main result).** For each protocol, leave one dataset out (4 protocols × 3
held-out datasets = 12 runs):

```bash
for proto in OUE OLH_Server HST_User HST_Server; do
  for test in zipf emoji fire; do
    train=$(printf '%s\n' zipf emoji fire | grep -vx "$test" | tr '\n' ' ')
    python main.py -d output/my_dataset -m ft_transformer \
        --protocol "$proto" \
        --training-method cross --train-dataset $train --test-dataset "$test" \
        -o "results/ft_transformer/${proto}/train_${train// /+}test_${test}"
  done
done
```

Use `--training-method three-way` (e.g. `--train-dataset zipf --test-dataset emoji --eval-dataset fire`)
to train on a single dataset and test on the other two. In cross modes the HP search and early stopping
only see the training datasets, so the test dataset stays unseen until final evaluation.

**In-dataset baseline.** Train and test on the same dataset (random row split), per protocol (12 runs). The
gap between this and the cross-dataset score measures how much is lost when moving to an unseen
distribution:

```bash
for proto in OUE OLH_Server HST_User HST_Server; do
  for ds in zipf emoji fire; do
    python main.py -d output/my_dataset -m ft_transformer \
        --protocol "$proto" --dataset "$ds" \
        -o "results/ft_transformer/${proto}/in_${ds}"
  done
done
```

Check the protocol strings actually present before running — the filter is an exact match:

```bash
python -c "import numpy as np, collections; c = np.load('output/my_dataset/config.npy', allow_pickle=True); \
print(collections.Counter(zip(c[:, 5], c[:, 2])))"
```

`--max-samples` caps the total rows **before** splitting. In `none` mode with the defaults
(`--test-size 0.2`, `--val-size 0.15`) about 65% of them end up in training. In `cross`/`three-way` modes
the cap covers train, test and eval datasets together, so each gets roughly its share of the sample. The subsample is stratified by label and seeded by
`--seed`, so it is reproducible. It does not reduce load-time memory: `features.npy` and `config.npy` are
still read in full, then indexed. Since all features are computed per experiment at generation time,
dropping rows does not change the feature values of the rows kept.

Note that `none` mode splits at the row level, so users from the same experiment can appear in both train
and test. Attackers in an experiment share a target set, so the in-dataset baseline is somewhat
optimistic. Cross-dataset runs don't have this issue.

### Hyperparameter grid search

When `--k-folds > 0` (the default), `main.py` runs a **grid search over `--hp-lr` × `--hp-dropout`** (and the
FT-Transformer axes for `ft_transformer`) by k-fold CV before final training. Each combination is evaluated with
`--k-folds`-fold CV; the configuration with the highest mean validation F1 is used for the final training run.
The default FT-Transformer grid is large, so pin axes (`--d-token 64 --n-heads 8 --n-layers 3`) or pass
`--no-hp-search` for a quick run.

`--pos-weight` is **not searched by default**. Pass `--hp-pos-weight` (e.g. `--hp-pos-weight auto 1.0 3.0`) to add
it as a grid axis. `auto` recomputes `neg_count / pos_count` per fold; a float pins the same weight everywhere.

The search only sees the training datasets: with `--training-method cross` or `three-way` it runs on the train+val
portion, and the selected configuration is then trained and evaluated on the real train → test split.

### MLP Layer Sizing

`RobustAttackerDetector` takes a `hidden_sizes` list instead of a fixed `256 → 128 → 64` stack. Each
entry becomes a `Linear → BatchNorm → LeakyReLU(0.1) → Dropout` block, with the last block using half
the dropout rate. Weights use He/Kaiming init matched to the LeakyReLU slope.

The default applies the **geometric pyramid rule** (Masters, 1993): seed the first hidden layer near
the input width, then halve on each subsequent layer. For a 17-feature input this gives
`[64, 32, 16]` (~4K parameters) versus the previous `[256, 128, 64]` (~47K).

```python
pyramid_hidden_sizes(input_dim=17)  # -> [64, 32, 16]
```

Sizing heuristics do not transfer reliably between problems, so treat the default as a starting point
and let CV decide — pass `--hp-hidden-sizes default` to search `DEFAULT_HIDDEN_SIZE_GRID` (`attacker_detector/frequency_oracles/config.py`):

| `hidden_sizes` | Params | Rationale |
|----------------|--------|-----------|
| `[256, 128, 64]` | ~47K | previous hardcoded default |
| `[128, 64, 32]` | ~13K | moderate taper |
| `[64, 32, 16]` | ~4K | geometric pyramid rule |
| `[64, 64, 32, 16]` | ~8K | deeper, gentler taper |

One caveat worth knowing when interpreting results: MLPs are
[uniquely sensitive to uninformative features](https://arxiv.org/pdf/2207.08815) because their
rotational invariance prevents them from ignoring a feature the way a decision tree can. If a shape
search produces little separation between configs, suspect the feature set before adding capacity.

### Generalizability Training

| Argument | Description | Default |
|----------|-------------|---------|
| `--training-method` | `none`, `cross`, or `three-way` | `none` |
| `--train-dataset` | One or more dataset types for training, e.g. `zipf` or `zipf emoji` | None |
| `--test-dataset` | Dataset type for testing | None |
| `--eval-dataset` | Dataset type for evaluation (three-way only) | None |

**Training methods:**

- **`none`** — Conventional training. All dataset types are mixed together and split randomly into train/val/test.
- **`cross`** — Cross-dataset generalizability. Train on one *or more* dataset types (combined), test on another. Val is carved from train.
- **`three-way`** — Full generalizability evaluation. Train on one type (or combination), test on a second, evaluate on a third.

### Output files

| File | Contents |
|------|----------|
| `model.pt` | Model checkpoint |
| `hp_search_results.csv` | Per-configuration mean / std CV metrics of the grid search (omitted with `--no-hp-search`) |
| `cv_results.csv` | Per-fold metrics of k-fold CV (best configuration, if the search ran) |
| `training_history.csv` | Per-epoch train loss and validation F1 / accuracy |
| `sensitivity_test_results.csv` | Metrics by ε, ratio, target size, dataset type |
| `sensitivity_eval_results.csv` | Same for the eval set (three-way only) |
| `sensitivity_*_*.png` | Sensitivity plots |
| `test_predictions.npz` | With `--save-predictions` |

### Baselines: FIAD and Diffstats

`--baseline` scores the FIAD and Diffstats detectors from [MDPA_LDP](https://github.com/Marvin-huoshan/MDPA_LDP) (Li et al., CCS 2025) instead of training a model. The ports are `attacker_detector/frequency_oracles/baselines/fiad.py` and `diffstats.py`; `runner.py` runs them.

Both detectors need a whole run's support matrix, which the dataset does not keep. Baseline mode therefore simulates the runs listed in `design.json` again, with the same generator, attack and n. Each run is seeded like the dataset's held-out replicate, so the users' true items and the target set are the same. Perturbation and attack randomness is fresh.

`--protocol` and `--dataset` (or `--test-dataset`) select the configs, the same way they do for training. FIAD needs `mlxtend`.

```bash
python main.py -d output/oat_apa_n500k/OUE --protocol OUE --dataset zipf \
    --baseline fiad diffstats -o results/oat_apa_n500k/baselines/Zipf_OUE
```

| Argument | Description | Default |
|----------|-------------|---------|
| `--baseline` | `fiad`, `diffstats`, or both. When both are given, they share each simulated run. | None |
| `--baseline-runs` | Simulated runs per config | the config's held-out replicate count (at least 1) |
| `--baseline-processors` | Processes per simulated run, for the generator and for FIAD's chunked itemset mining (same result at any count) | 4 |

Each method writes the following files to `-o/<method>/`:

- `sensitivity_test_results.csv`: same columns and slices as the DL file. Metrics are pooled over the users of each slice.
- `test_results.csv`: the overall row.
- `baseline_runs.csv`: one row per run, with TP/FP/FN/TN, precision, recall, F1, FPR, FNR and seconds. Rows are appended as each run finishes, and a rerun skips runs already listed.

`scripts/frequency_oracles/run_baselines.sh` loops this over every protocol and dataset of a data root. `scripts/plots/make_figures_v6.py --baselines measured` draws the results in place of the published curves.

## Studies

Each study has a driver in `attacker_detector/frequency_oracles/studies/<study>/` and a launcher in
`scripts/frequency_oracles/` that runs its stages in order. Launchers run in the foreground and
print their progress; the header of each launcher lists its stages and settings.

| Study | Driver (`attacker_detector/frequency_oracles/`) | Launcher (`scripts/frequency_oracles/`) |
|---|---|---|
| Threshold and scaling (feature scaling, fixed or pooled attacker share, threshold rule) | `studies/threshold_scaling/study.py`, `table.py` | `run_threshold_scaling_study.sh` |
| MSE threshold (threshold chosen on target-item MSE) | `studies/mse_threshold/study.py`, `table.py` | `run_mse_threshold_study.sh` |
| Higher attacker shares | `studies/high_beta_sweep/study.py` | `run_high_beta_study.sh` |
| Higher ε | the first two studies | `run_high_eps_study.sh` |
| OLH-User | the first two studies | `run_olh_user_study.sh` |
| Cross-sections (one ε, one attacker share) | the first two studies, `studies/cross_section_high_eps/study.py` | `run_cross_section_study.sh`, `run_cross_section_high_eps.sh` |
| MLP baseline (same features, rows, thresholds and held-out users as the FT-Transformers) | `studies/mlp_baseline/study.py` | `run_mlp_baseline.sh` |
| Missing parts of the MSE study | the studies above | `run_mse_study_missing.sh` |
| Feature analysis (from the initial features to the four of `v3`) | `studies/feature_analysis/study.py` | `run_feature_analysis.sh` |
| Training at one attacker share | `attacker_detector/reference_beta.py`, `utility_threshold.py` | `run_beta_fixed.sh` |
| Item gain ratio of removal defences | `analysis/igr.py`, `scripts/frequency_oracles/igr/run_igr.py` | `igr/run_igr_server.sh` (see `scripts/frequency_oracles/igr/README.md`) |
| Baselines on every protocol and dataset | `baselines/runner.py` | `run_baselines.sh` |
| Bloom-filter RAPPOR: detector under both threshold rules | the first two studies with the RAPPOR roots; `studies/rappor/epsilon_validation.py` | `run_rappor_study.sh` |
| Bloom-filter RAPPOR: mechanism and attacks | `studies/rappor/validation.py` | `run_rappor_validation.sh` |
| Bloom-filter RAPPOR: co-occurrence correction | `studies/rappor/correction_validation.py` | `run_rappor_correction.sh` |
| Bloom-filter RAPPOR: candidate selection and block estimation (F1 to F7) | `studies/rappor/feature_comparison.py` | `run_rappor_features.sh` |

Figure builders are in `scripts/plots/`; figures are written under `results/figures/`.

### Bloom-filter RAPPOR

RAPPOR runs on its native parameters. `d = 256, B = 128, h = 2, C = 8, f = 0.5` are fixed
(`frequency_oracles/config.py`); for an experimental ε the IRR parameters follow from
`p0 = 1 / (1 + exp(ε / (2h)))`, `p1 = 1 - p0`, `p = (p0 - f/2) / (1 - f)`, `q = 1 - p`, resolved once
(`protocols/rappor.py: settings`). The achieved ε is recomputed from `f, p, q, h` and stored next to the
requested one in every run directory, simulated run and scored row. ε = 6 is above what the fixed `f` and `h`
reach (4.39) and is reported as infeasible. The pilot of the three validation studies keeps `p = 0.25, q = 0.75`
(ε about 2.04).

```bash
bash scripts/frequency_oracles/run_rappor_study.sh params      # resolved parameter table, mechanism validation per ε (CPU, about a minute)
bash scripts/frequency_oracles/run_rappor_study.sh             # params, then ε 0.1 to 1.0 and ε 1, 2, 4 (GPU)
VARIANT=F5 bash scripts/frequency_oracles/run_rappor_study.sh main
```

The detector is the four-feature FT-Transformer of the other oracles, trained at one attacker share and on every
share, each with the fixed and the MSE-selected threshold. `VARIANT` selects how the target block behind
`block_projection` and `block_overlap` is estimated (`F5` compatibility-corrected moment, the default; `F4`
background-centred second moment; `F6` marginal weights alone; `F7` covariance). F4 fails on Zipf at ε = 4 (its block
locks onto a frequent genuine item); F5 does not. Every dataset is restricted to the first 256 items. FIAD and
Diffstats run on RAPPOR through an adaptation (`frequency_oracles/baselines/rappor_inputs.py`; part `baselines`). Outputs: `results/rappor_epsilon_validation/`, and for each design
`results/rappor_<variant>_[eps_1_2_4_]{threshold,mse_threshold}_study/` (`rappor_f5_...`; F4 runs have no variant in
the name, `results/rappor_mse_threshold_study/`). Figures: `python scripts/plots/make_rappor_study_figures.py` ->
`results/figures/frequency_oracle/rappor_mse_threshold_study/`.

The three validation studies (no model is trained) each take `all` or `smoke`:
`run_rappor_validation.sh` writes `results/rappor_validation/`, `run_rappor_correction.sh`
`results/rappor_correction/`, `run_rappor_features.sh` `results/rappor_feature_comparison/`; the last two read the
stored runs of the first. Method and results: `attacker_detector/frequency_oracles/studies/rappor/README.md`.

## Mean / variance

The benchmark for SR and PM has its own documentation:

- `attacker_detector/mean_variance/README.md`: the library, module by module
- `attacker_detector/mean_variance/methods/README.md`: the removal and recovery methods
- `scripts/mean_variance/README.md`: the command line (`scripts/mean_variance/run.py`) and the server launcher
  (`scripts/mean_variance/run_server.sh`)

```bash
python scripts/mean_variance/run.py smoke --config configs/mean_variance/smoke.yaml
```

Experiment settings are read from YAML files under `configs/mean_variance/` (not tracked in git).

## Tests

```bash
for suite in frequency_oracles rappor mean_variance reference_beta igr threshold_scaling mse_threshold feature_analysis; do
    python -m unittest discover -s tests/$suite -t .
done
```

The full set takes about nine minutes on a CPU. `tests/rappor` (124 tests, about one minute) also holds
regression tests that OUE, OLH and HST and their attacks are unchanged by the RAPPOR extension, and a miniature of
the threshold and MSE studies on RAPPOR roots.

## License

MIT
