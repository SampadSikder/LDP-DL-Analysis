"""Configuration constants for attacker detection."""




# Parameter display names for plots
PARAM_DISPLAY_MAP = {
    'epsilon': 'Epsilon ($\\epsilon$)',
    'attacker_ratio': 'Attacker Ratio ($\\beta$)',
    'target_set_size': 'Target Set Size ($r$)',
    'dataset_type': 'Dataset Type'
}

# Default training hyperparameters
DEFAULT_EPOCHS = 5
DEFAULT_BATCH_SIZE = 256
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_DROPOUT = 0.2
DEFAULT_TEST_SIZE = 0.2
DEFAULT_SEED = 42

DEFAULT_EPSILONS = [0.5, 0.7, 1.0, 1.5]
DEFAULT_RATIOS = [0.10, 0.15, 0.20]
DEFAULT_TARGET_SIZES = [2, 4, 6, 8]
DEFAULT_SPLITS = [2, 4, 6, 8]

DATASET_CONFIGS = {
    'zipf':  {'domain': 1024, 'n': 5000},
    'emoji': {'domain': 1496, 'n': 5000},
    'fire':  {'domain': 296,  'n': 5000},
}

DATASET_CONFIGS_FULL = {
    'zipf':  {'domain': 1024, 'n': 100000},
    'emoji': {'domain': 1496, 'n': 218477},
    'fire':  {'domain': 296,  'n': 723090},
}



# Bloom-filter RAPPOR. The mechanism runs on its native parameters; d, B, h, C and f are fixed and the IRR
# parameters p, q of an experimental epsilon are resolved once by protocols.rappor.settings().
RAPPOR_FIXED = {'d': 256, 'B': 128, 'h': 2, 'C': 8, 'f': 0.5}
# the epsilon values of the OUE / OLH / HST studies: main sweep (0.1 to 1.0) and higher-epsilon study (1, 2, 4, 6)
RAPPOR_EPSILONS = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 2.0, 4.0, 6.0]
# the pilot of the mechanism, correction and feature-comparison experiments: fixed by its IRR parameters, not
# by an epsilon (its privacy bound is about 2.0433 and is never labelled 2.0)
RAPPOR_PILOT = {'f': 0.5, 'p': 0.25, 'q': 0.75}
RAPPOR_EPSILON_TOLERANCE = 1e-9      # |achieved - requested| allowed when a setting is resolved
RAPPOR_VARIANTS = ('F4', 'F5', 'F6', 'F7')      # target-block estimators of the four features
# F5 (compatibility-corrected moment) is primary since 2026-12-21: F4 keeps the position pairs of one item and its block
# locks onto a frequent genuine item on Zipf at epsilon 4 (results/figures/frequency_oracle/rappor_mse_threshold_study)
RAPPOR_DEFAULT_VARIANT = 'F5'

DATASET_CONFIG_COLUMNS = [
    'target_set_size', 'attacker_ratio', 'protocol',
    'splits', 'epsilon', 'dataset_type'
]

DATASET_TYPES = ['zipf', 'emoji', 'fire']

DEFAULT_TABULAR_HP_GRID = {
    'lr':      [0.0005, 0.001, 0.003],
    'dropout': [0.1, 0.2, 0.3],
}


DEFAULT_HIDDEN_SIZE_GRID = [
    [256, 128, 64],
    [128, 64, 32],
    [64, 32, 16],
    [64, 64, 32, 16],
]

DEFAULT_FT_TRANSFORMER_GRID = {
    'd_token':           [32, 64, 128],
    'n_heads':           [4, 8],
    'n_layers':          [1, 2, 3],
    'ffn_d_multiplier':  [1.33],
    'attention_dropout': [0.1, 0.2],
    'residual_dropout':  [0.0, 0.1],
}
