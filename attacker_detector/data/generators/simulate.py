"""One simulated LDP run of a frequency oracle: true items, target set, fake users' reports and the server's view.

get_distribution_generator: item generator of a dataset (zipf, emoji, fire).
generate_perturbed_data: draws items and targets from the seed, then runs the protocol with its attack and returns
(support_list, labels, real distribution, estimate, supported-item count per user). Fake users are the last
round(n * ratio) rows.
"""

import math
import numpy as np

from .distributions import (
    generate_zipf_dist,
    generate_emoji_dist,
    generate_fire_dist,
)
from .attacks import (
    perturb_OUE_multi,
    perturb_OLH,
    HST_Server,
    HST_Users,
    build_support_list_1_OUE,
    build_support_list_1_OLH,
    build_support_list_1_OLH_Server,
)


def get_distribution_generator(dataset_type: str):
    generators = {
        'zipf': generate_zipf_dist,
        'emoji': generate_emoji_dist,
        'fire': generate_fire_dist,
    }
    return generators[dataset_type]


def generate_perturbed_data(
    epsilon: float,
    domain: int,
    n: int,
    protocol: str,
    ratio: float,
    target_set_size: int,
    splits: int,
    dataset_type: str = 'zipf',
    h_ao: int = 1,
    seed: int = None,
    processors: int = 4,
    olh_setting: str = 'server'
) -> tuple:
    if seed is not None:
        np.random.seed(seed)

    generator = get_distribution_generator(dataset_type)
    X, REAL_DIST = generator(n, domain, seed=seed)

    target_set_size = min(target_set_size, domain)
    target_set = set(np.random.choice(domain, size=target_set_size, replace=False))

    if protocol == "OLH":
        g = int(round(math.exp(epsilon))) + 1
        p = math.exp(epsilon) / (math.exp(epsilon) + g - 1)
        User_Seed = np.arange(n)
        Y = perturb_OLH(X, User_Seed, g, epsilon)

        if olh_setting == 'user':
            support_list, one_list, estimate_dist, _ = build_support_list_1_OLH(
                domain, Y, n, User_Seed, ratio, g, target_set,
                p, splits, h_ao, epsilon, processor=processors
            )
        else:
            support_list, one_list, estimate_dist, _ = build_support_list_1_OLH_Server(
                domain, Y, n, User_Seed, ratio, g, target_set,
                p, splits, h_ao, epsilon, processor=processors
            )

    elif protocol == "OUE":
        Y_data = perturb_OUE_multi(
            X=X,
            epsilon=epsilon,
            domain=domain,
            n=n,
            target_set=target_set,
            ratio=ratio,
            h_ao=h_ao,
            splits=splits,
            num_processes=processors
        )
        support_list, one_list, estimate_dist, _ = build_support_list_1_OUE(Y_data, n, epsilon)

    elif protocol == "HST_User":
        support_list, one_list, estimate_dist, _ = HST_Users(
            X=X,
            ratio=ratio,
            domain=domain,
            epsilon=epsilon,
            n=n,
            target_set=target_set,
            h_ao=h_ao,
            splits=splits
        )

    elif protocol == "HST_Server":
        support_list, one_list, estimate_dist, _ = HST_Server(
            X=X,
            ratio=ratio,
            domain=domain,
            epsilon=epsilon,
            n=n,
            target_set=target_set,
            splits=splits
        )
    else:
        raise ValueError(f"Unknown protocol: {protocol}")

    num_benign = int(n * (1 - ratio))
    labels = np.zeros(n)
    labels[num_benign:] = 1

    return support_list, labels, REAL_DIST, estimate_dist, one_list
