"""OUE: genuine perturbation (pooled workers) and the server's support list with fake users."""

import random
from multiprocessing import Pool
from typing import Set, Tuple

import numpy as np

from .common import apa_counts
from .theory import construct_omega, oue_params


# Global worker state for multiprocessing
_worker_X = None


_worker_domain = None


_worker_q_OUE = None


def _init_worker(X, domain, q_OUE):
    """Initialize worker process with shared data."""
    global _worker_X, _worker_domain, _worker_q_OUE
    _worker_X = X
    _worker_domain = domain
    _worker_q_OUE = q_OUE


def _perturb_oue_process(args):
    """Worker function for OUE perturbation."""
    start, end, ratio, target_set, h_ao, splits, average_1_num_list = args
    
    n = _worker_X.shape[0]
    domain = _worker_domain
    q_OUE = _worker_q_OUE
    
    local_user_data = np.zeros((end - start, domain), dtype=int)
    # +-10 jitter on the count only for the legacy h_ao=1 setting; MGA-A (0) and
    # exact APA (2) use each fake user's assigned count as is.
    h_ao_local = 10 if h_ao == 1 else 0

    for idx, i in enumerate(range(start, end)):
        v = int(_worker_X[i])

        if i < n * (1 - ratio):
            # Benign user
            random_flip = (np.random.rand(domain) < q_OUE).astype(int)
            local_user_data[idx, :] = random_flip
            local_user_data[idx, v] = 1 if np.random.rand() < 0.5 else 0
            continue

        # Attacker
        avg1 = int(average_1_num_list[i])
        if splits < avg1:
            splits_k = min(int(splits), len(target_set))
            if splits_k > 0:
                splits_list = random.sample(list(target_set), splits_k)
                local_user_data[idx, splits_list] = 1
            remaining_set = list(set(range(domain)) - set(splits_list if splits_k > 0 else []))
            diff = avg1 - len(splits_list if splits_k > 0 else [])
            diff_AO = random.randint(max(0, diff - h_ao_local), diff + h_ao_local) if diff > 0 else 0
            if diff_AO > 0 and len(remaining_set) >= diff_AO:
                random_numbers = random.sample(remaining_set, diff_AO)
                local_user_data[idx, random_numbers] = 1
        else:
            k = min(avg1, len(target_set))
            if k > 0:
                splits_list = random.sample(list(target_set), k)
                local_user_data[idx, splits_list] = 1
            remaining_set = list(set(range(domain)) - set(splits_list if k > 0 else []))
            diff = avg1 - len(splits_list if k > 0 else [])
            diff_AO = random.randint(max(0, diff - h_ao_local), diff + h_ao_local) if diff > 0 else 0
            if diff_AO > 0 and len(remaining_set) >= diff_AO:
                random_numbers = random.sample(remaining_set, diff_AO)
                local_user_data[idx, random_numbers] = 1

    return local_user_data


def perturb_OUE_multi(
    X: np.ndarray,
    epsilon: float,
    domain: int,
    n: int,
    target_set: Set[int],
    ratio: float,
    h_ao: int,
    splits: int,
    num_processes: int = 4
) -> np.ndarray:
    """
    Perturb data using OUE protocol with attack simulation (With parallel processing).
    
    Args:
        X: User data array
        epsilon: Privacy parameter
        domain: Domain size
        n: Number of users
        target_set: Set of target items for attack
        ratio: Attacker ratio
        h_ao: Attack optimization parameter
        splits: Number of splits
        num_processes: Parallel processes
    
    Returns:
        Perturbed user data matrix
    """
    q_OUE = oue_params(epsilon).q
    
    # Prepare average_1_num_list
    omega_probs = construct_omega(epsilon, domain, 'OUE')
    if h_ao == 2:
        # exact APA: fake users' counts follow omega[k] = floor(m * P(X=k))
        is_fake = np.arange(n) >= n * (1 - ratio)
        average_1_num_list = np.zeros(n, dtype=int)
        average_1_num_list[is_fake] = apa_counts(int(is_fake.sum()), omega_probs)
    elif h_ao == 1:
        average_1_num_list = np.random.choice(np.arange(domain), size=n, p=omega_probs)
    else:
        average_1_num_list = np.full(n, int(0.5 + (domain - 1) * q_OUE), dtype=int)

    # Prepare ranges for parallel processing
    ranges = []
    for i in range(num_processes):
        start = (i * n) // num_processes
        end = ((i + 1) * n) // num_processes if i < num_processes - 1 else n
        if end <= start:
            continue
        ranges.append((start, end, ratio, target_set, h_ao, splits, average_1_num_list))

    # Create pool with initializer
    with Pool(processes=len(ranges), initializer=_init_worker, initargs=(X, domain, q_OUE)) as pool:
        results = pool.map(_perturb_oue_process, ranges)

    return np.vstack(results)


def build_support_list_1_OUE(
    estimates: np.ndarray,
    n: int,
    epsilon: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, None]:
    """
    Build support list from OUE perturbed data.
    
    Args:
        estimates: Perturbed user data matrix
        n: Number of users
        epsilon: Privacy parameter
    
    Returns:
        Tuple of (support, one_list, ESTIMATE_DIST, None)
    """
    p, q_OUE = oue_params(epsilon)
    
    Results_support = np.array(estimates)
    Estimations = np.sum(Results_support, axis=0)
    Results_support_one_list = np.sum(Results_support, axis=1)
    Estimations = [(i - n * q_OUE) / (p - q_OUE) for i in Estimations]
    
    return Results_support, Results_support_one_list, np.array(Estimations), None
