"""Sensitivity analysis and visualization utilities."""

from typing import List, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from attacker_detector.frequency_oracles.config import PARAM_DISPLAY_MAP
from attacker_detector.frequency_oracles.dataset import (
    _CONF_TARGET_SET_SIZE,
    _CONF_ATTACKER_RATIO,
    _CONF_PROTOCOL,
    _CONF_SPLITS,
    _CONF_EPSILON,
    _CONF_DATASET_TYPE,
    _CONF_N,
)


_OAT_PARAMS = ('epsilon', 'attacker_ratio', 'target_set_size', 'splits')


def _sort_values(vals):
    try:
        return sorted(vals, key=float)
    except (TypeError, ValueError):
        return sorted(vals)


def run_sensitivity_analysis(
    model: nn.Module,
    X_test: np.ndarray,
    y_test: np.ndarray,
    device: torch.device,
    config_array: Optional[np.ndarray] = None,
    batch_size: int = 4096,
    oat_defaults: Optional[dict] = None,
    logit_threshold: Optional[float] = None,
) -> pd.DataFrame:
    """
    Evaluate model performance across parameter values.

    logit_threshold: None = flag when p > 0.5. A number = flag when the logit is
    above it (a frozen, validation-selected threshold).

    Args:
        model:        Trained model.
        X_test:       (N, F) float array of already-normalized features.
        y_test:       (N,) binary labels.
        device:       Torch device.
        config_array: (N, 9|10) array with columns
                      [target_set_size, attacker_ratio, protocol, splits,
                       epsilon, dataset_type, n, experiment_id, row_in_experiment,
                       (holdout)].
                      If None, per-parameter breakdown is skipped.
        batch_size:   Mini-batch size for inference.
        oat_defaults: {epsilon, attacker_ratio, target_set_size, splits} ->
                      default value, from a one-at-a-time design. 
    """
    model.eval()
    results = []

    print(f"Predicting on {len(X_test):,} samples (batch size: {batch_size})...")

    all_probs = []
    for i in range(0, len(X_test), batch_size):
        batch = torch.FloatTensor(X_test[i:i + batch_size]).to(device)
        with torch.no_grad():
            out = model(batch)
            if logit_threshold is None:
                out = torch.sigmoid(out)
            all_probs.append(out.cpu().numpy().flatten())
        del batch

    global_probs = np.concatenate(all_probs)
    if logit_threshold is None:
        global_preds = (global_probs > 0.5).astype(int)
    else:
        from attacker_detector.reference_beta import decide
        global_preds = decide(global_probs, logit_threshold).astype(int)
    y_true_all   = y_test.astype(int)

    def _row(param_type, label, value, mask, slice_name):
        y_t, y_p = y_true_all[mask], global_preds[mask]
        return {
            'Parameter_Type':  param_type,
            'Parameter_Label': label,
            'Value':           value,
            'Accuracy':  accuracy_score(y_t, y_p),
            'Precision': precision_score(y_t, y_p, zero_division=0),
            'Recall':    recall_score(y_t, y_p, zero_division=0),
            'F1_Score':  f1_score(y_t, y_p, zero_division=0),
            'Count':     int(mask.sum()),
            'Attackers': int(y_t.sum()),
            'Slice':     slice_name,
        }

    # Overall metrics
    results.append(_row('overall', 'Overall', 'all',
                        np.ones(len(y_true_all), dtype=bool), 'all'))

    if config_array is None:
        return pd.DataFrame(results)

    print("Calculating sensitivity metrics...")

    for col_name, display_name, val, mask, slice_name in _iter_slices(config_array, oat_defaults):
        results.append(_row(col_name, display_name, val, mask, slice_name))

    return pd.DataFrame(results)


def _iter_slices(config_array: np.ndarray, oat_defaults: Optional[dict] = None):
    """Yield (param, display label, value, row mask, slice name) for every
    per-parameter row of a sensitivity table. config_array rows are users
    (run_sensitivity_analysis) or whole LDP runs (sensitivity_table_from_counts)."""
    # Named column indices (attacker_detector/frequency_oracles/dataset.py's _CONF_* constants)
    # so this stays correct if config.npy's column layout changes.
    _COL_MAP = {
        'target_set_size': (_CONF_TARGET_SET_SIZE, PARAM_DISPLAY_MAP.get('target_set_size', 'Target Set Size')),
        'attacker_ratio':  (_CONF_ATTACKER_RATIO,  PARAM_DISPLAY_MAP.get('attacker_ratio',  'Attacker Ratio')),
        'protocol':        (_CONF_PROTOCOL,        PARAM_DISPLAY_MAP.get('protocol',        'Protocol')),
        'splits':          (_CONF_SPLITS,          PARAM_DISPLAY_MAP.get('splits',          'Splits')),
        'epsilon':         (_CONF_EPSILON,         PARAM_DISPLAY_MAP.get('epsilon',         'Epsilon')),
        'dataset_type':    (_CONF_DATASET_TYPE,    PARAM_DISPLAY_MAP.get('dataset_type',    'Dataset Type')),
        'n':               (_CONF_N,               PARAM_DISPLAY_MAP.get('n',               'Number of Users')),
    }

    # Under a one-at-a-time design, a swept parameter is only meaningful on the
    # rows where every other swept parameter sits at its default.
    oat_rest_mask = {}
    if oat_defaults:
        numeric = {p: config_array[:, _COL_MAP[p][0]].astype(np.float64)
                   for p in _OAT_PARAMS if p in oat_defaults}
        for p in numeric:
            rest = np.ones(len(config_array), dtype=bool)
            for q, vals in numeric.items():
                if q != p:
                    rest &= np.isclose(vals, float(oat_defaults[q]))
            oat_rest_mask[p] = rest

    for col_name, (col_idx, display_name) in _COL_MAP.items():
        col_vals = config_array[:, col_idx]
        rest = oat_rest_mask.get(col_name)
        slice_name = 'all' if rest is None else 'oat'

        for val in _sort_values(set(col_vals if rest is None else col_vals[rest])):
            mask = col_vals == val
            if rest is not None:
                mask &= rest
            if mask.any():
                yield col_name, display_name, val, mask, slice_name


def sensitivity_table_from_counts(
    run_config: np.ndarray,
    tp: np.ndarray,
    fp: np.ndarray,
    fn: np.ndarray,
    tn: np.ndarray,
    oat_defaults: Optional[dict] = None,
) -> pd.DataFrame:
    """Sensitivity table for detectors scored one LDP run at a time (FIAD,
    Diffstats -- attacker_detector/frequency_oracles/baselines/runner.py).

    Args:
        run_config:   (R, >= 7) str array, one row per run, in config.npy's
                      column layout.
        tp, fp, fn, tn: (R,) confusion counts of each run.
        oat_defaults: as in run_sensitivity_analysis.

    A slice's metrics come from its summed counts, so they are the metrics
    run_sensitivity_analysis would report on the same users, in the same columns.
    """
    counts = np.stack([tp, fp, fn, tn], axis=1).astype(np.int64)

    def _row(param_type, label, value, mask, slice_name):
        TP, FP, FN, TN = (int(c) for c in counts[mask].sum(axis=0))
        n = TP + FP + FN + TN
        return {
            'Parameter_Type':  param_type,
            'Parameter_Label': label,
            'Value':           value,
            'Accuracy':  (TP + TN) / n if n else 0.0,
            'Precision': TP / (TP + FP) if TP + FP else 0.0,
            'Recall':    TP / (TP + FN) if TP + FN else 0.0,
            'F1_Score':  2 * TP / (2 * TP + FP + FN) if TP else 0.0,
            'Count':     n,
            'Attackers': TP + FN,
            'Slice':     slice_name,
        }

    results = [_row('overall', 'Overall', 'all', np.ones(len(counts), dtype=bool), 'all')]
    for col_name, display_name, val, mask, slice_name in _iter_slices(run_config, oat_defaults):
        results.append(_row(col_name, display_name, val, mask, slice_name))
    return pd.DataFrame(results)


def plot_sensitivity_metric(
    sensitivity_df: pd.DataFrame,
    metric: str = 'F1_Score',
    save_path: str = None,
) -> None:
    sns.set_style("whitegrid")
    sns.set_context("paper", font_scale=1.2)

    params = ['epsilon', 'attacker_ratio', 'target_set_size', 'splits', 'n']
    labels = ['$\\epsilon$', '$\\beta$', '$r$', 'splits', '$n$']

    fig, axes = plt.subplots(1, len(params), figsize=(6 * len(params), 5))
    line_color = '#1f77b4'

    for i, param in enumerate(params):
        ax = axes[i]
        data = sensitivity_df[sensitivity_df['Parameter_Type'] == param].copy()

        if len(data) == 0:
            ax.set_title(f"No data for {param}")
            continue

        # Ensure Value is numeric (may be object dtype when mixed with string params)
        data['Value'] = pd.to_numeric(data['Value'])

        ax.plot(
            data['Value'], data[metric],
            marker='X', markersize=8,
            linestyle='--', linewidth=2,
            color=line_color, label='Proposed DL Model'
        )

        ax.set_xlabel(labels[i], fontsize=14, fontweight='bold')
        if i == 0:
            ax.set_ylabel(metric.replace('_', ' '), fontsize=14, fontweight='bold')

        ax.set_ylim(-0.05, 1.05)

        if param in ('target_set_size', 'splits'):
            ax.set_xticks(data['Value'].unique())

        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)

    plt.suptitle(
        f"Impact of Parameters on {metric.replace('_', ' ')}",
        fontsize=16, y=1.05
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    else:
        plt.savefig(f'sensitivity_{metric.lower()}.png', dpi=150, bbox_inches='tight')
        print(f"Plot saved to: sensitivity_{metric.lower()}.png")

    plt.close(fig)
