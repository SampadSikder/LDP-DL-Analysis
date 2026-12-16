"""Repository locations shared by every module."""

import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS_DIR = os.path.join(REPO_ROOT, 'datasets')
RESULTS_DIR = os.path.join(REPO_ROOT, 'results')
