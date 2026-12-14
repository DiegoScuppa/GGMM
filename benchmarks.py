"""
Instances of the benchmarks.  Real data in files of DATA_DIR (see data_generation.py), synthetic instances generated
when loaded from a seed (base seed of config.py and parameters of the instance, see data_generation.py):

    QP      no file (QP_SEED)                      sparse QP, s = int(QP_SPARSITY * n), one instance for every
                                                   (n, cond, id) in QP_SIZES x QP_CONDS x QP_IDS
    LR      DATA_DIR/LR/LR_<dataset>.pkl           sparse logistic regression, one instance for every
                                                   (dataset, s) in LR_DATASETS x LR_S
    MC      no file (MC_SEED)                      1-bit matrix completion of rank r, rho r (2n - r) observed
                                                   entries (feasible triples (n, r, rho): mc_specs)
    movies  DATA_DIR/movies/ratings.pkl            1-bit matrix completion on MovieLens, one instance
                                                   for every rank r in MOVIES_RANKS
    SPR     no file                                sparse phase retrieval on the l1 sphere ||x||_1 = ||x_nat||_1, one
                                                   instance for every (n, m/n, k/n, seed) in SPR_SIZES x SPR_RATIOS x
                                                   SPR_SPARSITY x SPR_SEEDS

build_instances(cfg, benchmark) returns the list of instances selected in config.py (plain dicts, cheap to send
to the worker processes); load_problem(instance) reads the data and builds the problem in the worker.
"""

import os
import pickle

from problems import (OneBitMatrixCompletion, SparseLogisticRegression, SparsePhaseRetrieval,
                      SparseQuadraticProblem)

BENCHMARKS = ('QP', 'LR', 'MC', 'movies', 'SPR')


_MISSING = set()     # missing data files already reported


def _file_instance(name, benchmark, path, **params):
    """Instance with a data file; None (with a warning, once per file) if the file is missing."""
    if not os.path.exists(path):
        if path not in _MISSING:
            _MISSING.add(path)
            print('Warning: missing data file {}, its instances are skipped (see README.md)'.format(path))
        return None
    # The file size is used to start the most expensive runs first.
    return {'name': name, 'benchmark': benchmark, 'path': path, 'size': os.path.getsize(path), **params}


def build_instances(cfg, benchmark):
    data = cfg.DATA_DIR
    instances = []

    if benchmark == 'QP':
        for n in cfg.QP_SIZES:
            for cond in cfg.QP_CONDS:
                for i in cfg.QP_IDS:
                    s = int(cfg.QP_SPARSITY * n)
                    instances.append({'name': 'QP_{}_{}_{}_s{}'.format(n, cond, i, s), 'benchmark': benchmark,
                                      'path': None, 'size': n * n, 'n': n, 'cond': cond, 'id': i, 's': s,
                                      'seed': cfg.QP_SEED})

    elif benchmark == 'LR':
        for dataset in cfg.LR_DATASETS:
            path = os.path.join(data, 'LR', 'LR_{}.pkl'.format(dataset))
            for s in cfg.LR_S:
                instances.append(_file_instance('LR_{}_s{}'.format(dataset, s), benchmark, path, s=s, lam=cfg.LR_LAM))

    elif benchmark == 'MC':
        from data_generation import mc_name, mc_specs
        for n, r, rho in mc_specs(cfg.MC_SIZES, cfg.MC_RANKS, cfg.MC_RHOS):
            # size: the cost is driven by the dense n x n iterates
            instances.append({'name': mc_name(n, r, rho), 'benchmark': benchmark, 'path': None, 'size': n * n,
                              'n': n, 'r': r, 'rho': rho, 'lam': cfg.MC_LAM, 'seed': cfg.MC_SEED})

    elif benchmark == 'movies':
        path = os.path.join(data, 'movies', 'ratings.pkl')
        for r in cfg.MOVIES_RANKS:
            inst = _file_instance('movies_ratings_r{}'.format(r), benchmark, path, s=r, lam=cfg.MC_LAM)
            if inst is not None:
                inst['size'] *= r     # the cost grows with the rank: largest ranks first
            instances.append(inst)

    elif benchmark == 'SPR':
        for n in cfg.SPR_SIZES:
            for ratio in cfg.SPR_RATIOS:
                for sp_ in cfg.SPR_SPARSITY:
                    m, k = int(round(ratio * n)), max(1, int(round(sp_ * n)))
                    for seed in cfg.SPR_SEEDS:
                        instances.append({'name': 'SPR_{}_m{}_k{}_{}'.format(n, m, k, seed), 'benchmark': benchmark,
                                          'path': None, 'size': m * n, 'n': n, 'm': m, 'k': k, 'seed': seed})

    else:
        raise ValueError('unknown benchmark {} (use one of {})'.format(benchmark, BENCHMARKS))

    return [inst for inst in instances if inst is not None]


def load_problem(instance):
    benchmark = instance['benchmark']
    if benchmark == 'QP':
        from data_generation import qp_data
        Q, c = qp_data(instance['n'], instance['cond'], instance['id'], seed=instance['seed'])
        return SparseQuadraticProblem(s=instance['s'], Q=Q, c=c)
    if benchmark == 'MC':
        from data_generation import mc_data
        Y = mc_data(instance['n'], instance['r'], instance['rho'], seed=instance['seed'])
        return OneBitMatrixCompletion(s=instance['r'], Y=Y, lam=instance['lam'])
    if benchmark == 'SPR':
        return SparsePhaseRetrieval(instance['n'], instance['m'], instance['k'], seed=instance['seed'])

    with open(instance['path'], 'rb') as fh:
        data = pickle.load(fh)
    if benchmark == 'LR':
        return SparseLogisticRegression(s=instance['s'], X=data['X'], y=data['y'], lam=instance['lam'])
    if benchmark == 'movies':
        return OneBitMatrixCompletion(s=instance['s'], Y=data['X'], lam=instance['lam'])
    raise ValueError('unknown benchmark {}'.format(benchmark))
