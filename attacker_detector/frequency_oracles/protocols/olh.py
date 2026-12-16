"""OLH: genuine perturbation, fake users of OLH-User (hash search) and OLH-Server (bucket choice)."""

import random
from functools import partial
from multiprocessing import Pool

import numpy as np
import xxhash
from tqdm import tqdm

from .common import apa_counts, apa_quota
from .theory import construct_omega, olh_params


num_samples = 1000000


def perturb_OLH(X, User_Seed, g, epsilon):
    '''Genuine OLH reports (MDPA_LDP's perturb_ideal): user i hashes its true
    item with its own seed and keeps that bucket with prob p - q, otherwise draws
    a bucket uniformly from all g -- so the true bucket is reported with prob p
    and each other bucket with q = 1 / (e^eps + g - 1).

    Fake users' entries are computed too but never read: their reports are
    replaced by the attack vectors.
    '''
    g, p, q, _ = olh_params(epsilon, g)
    n = len(X)
    Y = np.empty(n, dtype=np.int64)
    for i in range(n):
        Y[i] = xxhash.xxh3_64(str(int(X[i])).encode(), seed=int(User_Seed[i])).intdigest() % g
    perturb = np.random.random_sample(n) > p - q
    Y[perturb] = np.random.randint(0, g, size=int(perturb.sum()))
    return Y


def process_user_seeds(i, User_Seed_noattack, Y_Nattack, domain, g):
    local_estimate = np.zeros(domain)
    user_seed = User_Seed_noattack[i]
    for v in range(domain):
        if Y_Nattack[i] == (xxhash.xxh3_64(str(v).encode(), seed=int(user_seed)).intdigest() % g):
            local_estimate[v] += 1
    # Apply the correction factor
    local_estimate = local_estimate
    return local_estimate


def find_hash_function(seed_list, target_set, domain_eliminate, g, num_map_AO):
    # log the max projection number
    best_score = -np.inf
    # log the best projection seed
    best_seed = -1
    # log the target mapped
    best_target_mapped = None
    # log the best hash value
    best_hash_value = None
    # log the min gap
    best_gap = None
    for seed in seed_list:
        hash_projection_list = np.zeros(g)
        hash_other_projection_list = np.zeros(g)
        hash_result = None
        for item in target_set:
            hash_result = xxhash.xxh3_64(str(item).encode(), seed=seed).intdigest() % g
            hash_projection_list[hash_result] += 1
        for item in domain_eliminate:
            hash_result = xxhash.xxh3_64(str(item).encode(), seed=seed).intdigest() % g
            hash_other_projection_list[hash_result] += 1
        score = hash_projection_list - np.abs(num_map_AO - hash_projection_list - hash_other_projection_list)
        current_best_score = np.max(score)
        max_indices = np.where(score == current_best_score)[0]
        current_max_target_mapped = hash_projection_list[max_indices]
        current_untarget_mapped = hash_other_projection_list[max_indices]
        current_hash_value = max_indices
        current_gap = np.abs(num_map_AO - current_max_target_mapped - current_untarget_mapped)
        if current_best_score > best_score:
            best_seed = seed
            best_score = current_best_score
            best_hash_value = current_hash_value
            best_gap = current_gap
            best_target_mapped = current_max_target_mapped
    if best_seed == -1:
        return -1, 0.0, None
    return best_seed, best_gap, best_target_mapped, best_hash_value


def process_attacker_User(attacker_args, n, ratio, target_set, g, domain, splits, num_seeds=num_samples):
    '''
    Craft one OLH-User fake report.
    :param attacker_args: (i, attacker_seed, num_map_AO) where num_map_AO is the
        support count this fake user aims for (drawn from omega under APA)
    :return: (index in User_Seed, attack_vector)
    '''
    i, attacker_seed, num_map_AO = attacker_args
    # Per-attacker RNG: forked pool workers would otherwise share random state
    rng = random.Random(int(attacker_seed))
    average_project_hash = int(domain / g)
    vector = np.zeros(domain, dtype=int)
    if splits < average_project_hash:
        # Split the target set for each user
        splits_list = rng.sample(sorted(target_set), splits)
        # Every other item counts toward the bucket size, so the crafted
        # report's support is matched to num_map_AO as a whole
        remaining_set = set(range(domain)) - set(splits_list)
        seed_list = rng.sample(range(1, 10000000), num_seeds)
        best_seed, best_gap, current_max_target_mapped, best_hash_value = find_hash_function(seed_list, splits_list,
                                                                                             remaining_set, g,
                                                                                             int(num_map_AO))
    else:
        print('splits > averge_project_hash')
        exit(0)
    # Calculate the index in User_Seed to update
    index = int(n * (1 - ratio) + i)
    # find_hash_function returns every tied bucket; report the first
    best_hash_value = int(best_hash_value[0])
    for v in range(domain):
        hashed_value = xxhash.xxh3_64(str(v).encode(), seed=int(best_seed)).intdigest() % g
        if hashed_value == best_hash_value:
            vector[v] = 1
   # print(f'attacker:{i}, target_map:{current_max_target_mapped}, diff:{best_gap}, h_ao:{h_ao}, splits:{splits}')
    return index, vector


def best_hash_outcomes(num_map, splits, domain, g, num_seeds=num_samples):
    '''Outcome distribution of one OLH-User fake user's hash search, without hashing.

    find_hash_function tries num_seeds hash seeds and keeps the (seed, bucket) with the highest
        score = t - |num_map - S|
    t = how many of the user's `splits` targets the bucket holds, S = how many items it holds in all.
    Hashing 1,000,000 seeds over the whole domain for every fake user is not feasible in a simulation
    (about 10^9 hash evaluations per fake user), so the result of that search is drawn from its exact
    distribution under the standard model of a hash function (every item lands in one of the g buckets
    uniformly and independently; xxhash behaves so -- tests/threshold_scaling/test_olh_user.py checks it
    against the literal search):

      one bucket: t ~ Bin(splits, 1/g), S - t ~ Bin(domain - splits, 1/g), independent
      one seed:   P(best bucket >= s) = 1 - (1 - P(bucket >= s))^g     (buckets taken as independent)
      N seeds:    P(best >= s) = 1 - (1 - P(seed >= s))^N
    and, given the best score s, the chosen bucket's (t, S) in proportion to its probability among the
    buckets with that score.

    :return: (t, S, prob) arrays over every possible outcome; prob sums to 1
    '''
    from scipy.stats import binom
    num_map, r, R = int(num_map), int(splits), int(domain) - int(splits)
    pt = binom.pmf(np.arange(r + 1), r, 1.0 / g)
    po = binom.pmf(np.arange(R + 1), R, 1.0 / g)
    cpo = np.concatenate([[0.0], np.cumsum(po)])            # cpo[k] = P(O < k)

    def p_bucket(s):        # P(one bucket scores >= s): O in [num_map - 2t + s, num_map - s]
        tot = 0.0
        for t in range(max(s, 0), r + 1):
            lo, hi = max(num_map - 2 * t + s, 0), min(num_map - s, R)
            if lo <= hi:
                tot += pt[t] * (cpo[hi + 1] - cpo[lo])
        return tot

    t_out, s_out, p_out = [], [], []
    upper, s = 0.0, r                                       # upper = P(best >= s + 1)
    while True:
        pb = min(p_bucket(s), 1.0)
        p_seed = -np.expm1(g * np.log1p(-pb)) if pb < 1 else 1.0
        at_least = -np.expm1(num_seeds * np.log1p(-p_seed)) if p_seed < 1 else 1.0
        mass = at_least - upper
        if mass > 0:
            ts, ss, ws = [], [], []
            for t in range(max(s, 0), r + 1):
                for S in {num_map - (t - s), num_map + (t - s)}:
                    if 0 <= S - t <= R:
                        ts.append(t), ss.append(S), ws.append(pt[t] * po[S - t])
            ws = np.asarray(ws)
            if ws.sum() > 0:
                t_out += ts
                s_out += ss
                p_out += list(mass * ws / ws.sum())
        upper = max(upper, at_least)
        if upper >= 1 - 1e-12 or s < -(domain + r):
            break
        s -= 1
    p_out = np.asarray(p_out)
    return np.asarray(t_out), np.asarray(s_out), p_out / p_out.sum()


def simulated_hash_search_vectors(num_map_list, target_set, splits, domain, g, num_seeds=num_samples):
    '''Report vectors of the fake users of an OLH-User run, each the bucket its hash search would pick
    (best_hash_outcomes): t of its own `splits` targets and S - t of the other items, both uniformly
    chosen (which items a random hash puts in a bucket is uniform by symmetry). Uses np.random, so the
    run's seed fixes the result.'''
    targets = np.array(sorted(target_set))
    vectors = np.zeros((len(num_map_list), domain))
    cache = {}
    for i, num_map in enumerate(num_map_list):
        num_map = int(num_map)
        if num_map not in cache:
            cache[num_map] = best_hash_outcomes(num_map, splits, domain, g, num_seeds)
        t_all, s_all, prob = cache[num_map]
        j = np.random.choice(len(prob), p=prob)
        t, S = int(t_all[j]), int(s_all[j])
        own = np.random.choice(targets, splits, replace=False)
        others = np.setdiff1d(np.arange(domain), own, assume_unique=False)
        vectors[i, own[np.random.permutation(splits)[:t]]] = 1
        vectors[i, np.random.choice(others, S - t, replace=False)] = 1
    return vectors


def build_support_list_1_OLH(domain, Y, n, User_Seed, ratio, g, target_set, p, splits, h_ao=0, e=1.0, processor=100,
                             hash_search='simulated', num_seeds=num_samples):
    '''
    build the support list matrix under OLH-User
    :param h_ao: the attack, as for the other protocols (generation.design.ATTACK_H_AO):
        0 MGA-A: every fake user aims for the expected support d/g
        2 APA: the fake users' support counts follow the genuine histogram exactly, floor(m * P(K=k))
          users aim for k (apa_counts, the same quota as OUE / HST_User)
        1 legacy APA-like: each fake user's aim drawn from the genuine distribution
    :param hash_search: 'simulated' draws the outcome of each fake user's search over num_seeds hash seeds
        from its exact distribution (best_hash_outcomes); 'literal' hashes num_seeds seeds per fake user
        (process_attacker_User; only feasible for a small num_seeds)
    :param e: privacy budget epsilon
    '''
    # Calculate the number of attackers
    num_attackers = int(round(n * ratio))

    h_ao = int(h_ao)
    if h_ao == 2:
        omega_probs = construct_omega(e, domain, 'OLH_User', g=g)
        num_map_list = apa_counts(num_attackers, omega_probs)
    elif h_ao == 1:
        omega_probs = construct_omega(e, domain, 'OLH_User', g=g)
        num_map_list = np.random.choice(np.arange(domain), size=num_attackers, p=omega_probs)
    else:
        # MGA-A: expected support d/g with uniform jitter. With more buckets than items per bucket can fill

        num_map = max(int(domain / g), 1)
        jitter = 10 * h_ao
        num_map_list = np.random.randint(num_map - jitter, num_map + jitter + 1, size=num_attackers)
        num_map_list = np.maximum(num_map_list, 0)
    

    if hash_search == 'simulated':
        vector_matrix = simulated_hash_search_vectors(num_map_list, target_set, splits, domain, g, num_seeds)
    elif hash_search == 'literal':
        attacker_seeds = np.random.randint(0, 2**31 - 1, size=num_attackers)
        attacker_args = list(zip(range(num_attackers), attacker_seeds, num_map_list))
        process_attacker_partial = partial(
            process_attacker_User, n=n, ratio=ratio, target_set=target_set, g=g, domain=domain, splits=splits,
            num_seeds=num_seeds)
        with Pool(processes=processor) as pool:
            results = list(tqdm(pool.imap(process_attacker_partial, attacker_args), total=num_attackers,
                                desc='Finding optimal seeds'))
        vector_matrix = np.zeros((num_attackers, domain))
        for i, (index, best_vector) in enumerate(results):
            vector_matrix[i, :] = best_vector
    else:
        raise ValueError(f'unknown hash_search {hash_search!r}')

    # Create a partial function with fixed arguments for processing user seeds
    process_partial = partial(
        process_user_seeds,
        User_Seed_noattack=User_Seed,
        Y_Nattack=Y,
        domain=domain,
        g=g
    )

    # Process user seeds across multiple processes
    with Pool(processes=processor) as pool:
        estimates = pool.map(process_partial, range(n - num_attackers))
    # input attack's estimate
    '''with Pool(processes=processor) as pool:
        estimates_input = pool.map(process_partial, range(int(n)))'''

    # Combine the results from all attackers
    estimates = np.array(estimates)
    # estimates_input = np.array(estimates_input)
    # estimates_input = estimates_input.reshape(int(n), domain)
    estimates = np.vstack((estimates, vector_matrix))
    estimates = estimates.reshape(int(n), domain)
    Results_support = estimates
    Results_support_one_list = np.sum(Results_support, axis=1)
    Estimations = np.sum(Results_support, axis=0)
    # Estimations_input = np.sum(estimates_input, axis=0)
    a = 1.0 * g / (p * g - 1)
    b = 1.0 * n / (p * g - 1)
    Estimations = a * Estimations - b
    # Estimations_input = a * Estimations_input - b
    Estimations_input = None
    return Results_support, Results_support_one_list, Estimations, Estimations_input


def process_attacker_server(i, n, ratio, target_set, g, domain, User_Seed, splits):
    '''
    Function to process each attacker.
    Each attacker finds the best hash value and constructs a vector based on it.

    :param i: Index of the attacker.
    :param n: Total number of users.
    :param ratio: Ratio of attackers to total users.
    :param target_set: Set of target items.
    :param g: Range of hash function outputs (modulo value).
    :param domain: Total domain size.
    :param User_Seed: List of hash seeds for users.
    :return: Tuple of (index in User_Seed, attack_vector).
    '''
    # Calculate the index in User_Seed
    index = int(n * (1 - ratio) + i)
    user_seed = User_Seed[index]

    # Compute hash values for all target items
    target_hashes = {}
    splits_list = random.sample(list(target_set), splits)
    for t in splits_list:
        hashed_value = xxhash.xxh3_64(str(t).encode(), seed=int(user_seed)).intdigest() % g
        if hashed_value in target_hashes:
            target_hashes[hashed_value] += 1
        else:
            target_hashes[hashed_value] = 1

    # Find the hash value that maps the most target items
    best_hashed_value = max(target_hashes, key=target_hashes.get)
    max_target_count = target_hashes[best_hashed_value]

    # Construct the attack vector
    attack_vector = np.zeros(domain)
    for v in range(domain):
        hashed_value = xxhash.xxh3_64(str(v).encode(), seed=int(user_seed)).intdigest() % g
        if hashed_value == best_hashed_value:
            attack_vector[v] = 1

    return index, attack_vector


def _olh_server_buckets(index_seed, g, domain):  # uint16: g = 404 at epsilon 6 does not fit uint8
    '''Bucket h_seed(v) of every item v under one fake user's server-assigned
    hash -- the user's whole choice set (bucket b supports h^-1(b)).'''
    index, user_seed = index_seed
    buckets = np.empty(domain, dtype=np.uint16)
    for v in range(domain):
        buckets[v] = xxhash.xxh3_64(str(v).encode(), seed=int(user_seed)).intdigest() % g
    return index, buckets


def choose_server_apa_buckets(sizes, coverage, omega_probs, mode='hist'):
    '''Pick one bucket per fake user for server-side APA (S-APA).

    In OLH-Server a fake user can only choose which of its g buckets to report,
    and that choice fixes both its support count (bucket size) and how many of
    its targets it covers. Both modes make the fake users' count histogram
    follow the genuine one, omega[k] = floor(m * P(X=k)) (apa_quota):

      'user'  each fake user draws its own count k* (apa_counts) and takes the
              bucket whose size is closest to k*; coverage only breaks ties.
      'hist'  the quota is enforced over the whole population: (user, bucket)
              pairs are taken in order of coverage while their count bin still
              has room, so coverage decides who fills which bin. Users whose
              bins are all full take the bucket whose bin has the most room left.

    :param sizes: (m, g) support count of each bucket
    :param coverage: (m, g) number of the user's targets in each bucket
    :return: (m,) chosen bucket per fake user
    '''
    m, g = sizes.shape
    rows = np.arange(m)
    if mode == 'user':
        k_star = apa_counts(m, omega_probs)
        # Lexicographic: count distance first, then more targets covered.
        score = np.abs(sizes - k_star[:, None]) * (g + 1 + coverage.max()) - coverage
        return np.argmin(score, axis=1)
    if mode != 'hist':
        raise ValueError(f"Unknown server APA mode: {mode}")

    quota = apa_quota(m, omega_probs)
    remaining = np.concatenate([quota, np.zeros(max(0, sizes.max() + 1 - len(quota)), np.int64)])
    chosen = np.full(m, -1, dtype=np.int64)
    # Random order first so equal-coverage pairs are taken in random order.
    pairs = np.random.permutation(m * g)
    pairs = pairs[np.argsort(-coverage.ravel()[pairs], kind='stable')]
    for pair in pairs:
        j, b = divmod(int(pair), g)
        k = sizes[j, b]
        if chosen[j] < 0 and remaining[k] > 0:
            chosen[j] = b
            remaining[k] -= 1
    for j in np.flatnonzero(chosen < 0):
        b = int(np.argmax(remaining[sizes[j]]))
        chosen[j] = b
        remaining[sizes[j, b]] -= 1
    return chosen


def _olh_server_apa_vectors(n, num_attackers, User_Seed, g, domain, target_set,
                            splits, epsilon, processor, mode):
    '''Fake users' support vectors under server-side APA (see
    choose_server_apa_buckets). Subsets are drawn here, from the caller's
    seeded np.random state, so workers need no randomness of their own.'''
    start = n - num_attackers
    targets = np.array(sorted(target_set))
    subsets = np.array([np.random.choice(targets, splits, replace=False)
                        for _ in range(num_attackers)]).reshape(num_attackers, splits)

    work = [(start + i, User_Seed[start + i]) for i in range(num_attackers)]
    with Pool(processes=processor) as pool:
        results = list(tqdm(
            pool.imap(partial(_olh_server_buckets, g=g, domain=domain), work, chunksize=64),
            total=num_attackers,
            desc='Hashing attackers (S-APA)'
        ))
    buckets = np.empty((num_attackers, domain), dtype=np.uint16)
    for index, row in results:
        buckets[index - start] = row

    sizes = np.stack([(buckets == b).sum(axis=1) for b in range(g)], axis=1)
    target_buckets = np.take_along_axis(buckets, subsets, axis=1)
    coverage = np.stack([(target_buckets == b).sum(axis=1) for b in range(g)], axis=1)
    chosen = choose_server_apa_buckets(
        sizes, coverage, construct_omega(epsilon, domain, 'OLH_Server', g=g), mode)
    return (buckets == chosen[:, None].astype(np.uint16)).astype(np.float64)


def build_support_list_1_OLH_Server(domain, Y, n, User_Seed, ratio, g, target_set, p, splits, h_ao=0, epsilon=1.0, processor=100, server_apa='hist'):
    '''
    build the support list matrix
    h_ao=2 runs server-side APA (choose_server_apa_buckets, mode server_apa);
    any other h_ao runs MGA-A (best-covering bucket per fake user).
    :return:
    '''
    # Calculate the number of attackers
    num_attackers = int(round(n * ratio))
    num_normal = int(n - num_attackers)

    if h_ao == 2:
        vector_matrix = _olh_server_apa_vectors(
            n, num_attackers, User_Seed, g, domain, target_set, splits,
            epsilon, processor, server_apa)
    else:
        # Prepare the partial function with fixed arguments for multiprocessing
        process_attacker_partial = partial(
            process_attacker_server,
            n=n,
            ratio=ratio,
            target_set=target_set,
            g=g,
            domain=domain,
            User_Seed=User_Seed,
            splits=splits
        )

        # Parallel execution of process_attacker_server using multiprocessing
        with Pool(processes=processor) as pool:
            # Use imap to process in parallel and tqdm for progress bar
            results = list(tqdm(
                pool.imap(process_attacker_partial, range(num_attackers)),
                total=num_attackers,
                desc='Processing attackers'
            ))

        vector_matrix = np.zeros((num_attackers, domain))
        # Update User_Seed with the results from all attackers
        for i, (index, best_vector) in enumerate(results):
            vector_matrix[i, :] = best_vector

    # Create a partial function with fixed arguments for processing user seeds
    process_partial = partial(
        process_user_seeds,
        User_Seed_noattack=User_Seed,
        Y_Nattack=Y,
        domain=domain,
        g=g
    )

    # Process user seeds across multiple processes
    with Pool(processes=processor) as pool:
        estimates = pool.map(process_partial, range(int(num_normal)))
    # input attack's estimate
    '''with Pool(processes=processor) as pool:
        estimates_input = pool.map(process_partial, range(int(n)))'''

    # Combine the results from all attackers
    estimates = np.array(estimates)
    # estimates_input = np.array(estimates_input)
    # estimates_input = estimates_input.reshape(int(n), domain)
    estimates = np.vstack((estimates, vector_matrix))
    estimates = estimates.reshape(int(n), domain)
    Results_support = estimates
    Results_support_one_list = np.sum(Results_support, axis=1)
    Estimations = np.sum(Results_support, axis=0)
    # Estimations_input = np.sum(estimates_input, axis=0)
    a = 1.0 * g / (p * g - 1)
    b = 1.0 * n / (p * g - 1)
    Estimations = a * Estimations - b
    # Estimations_input = a * Estimations_input - b
    Estimations_input = None
    return Results_support, Results_support_one_list, Estimations, Estimations_input
