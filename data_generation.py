"""
Data of the benchmarks.

Synthetic benchmarks: no data files, every instance is generated when loaded from a seed derived from the base seed
of config.py and from its parameters, so it is reproducible on its own (any subset of instances, any order):

    QP      qp_data(n, cond, id, seed)          RandomState([seed, n, cond, id])
    MC      mc_data(n, r, rho, seed)            RandomState([seed, n, r, rho])
    (SPR: in problems.py, from the seed of the instance)

Real data (files in config.DATA_DIR, built by this script from the raw data, downloaded from the original sources):

    python data_generation.py LR [names]   LIBSVM binary datasets (LIBSVM_URL; rcv1 from scikit-learn, see
                                           read_rcv1_binary) -> data/LR/LR_<name>.pkl (scaled features; all the
                                           datasets of config.LR_DATASETS if no name is given)
    python data_generation.py movies       MovieLens ml-latest-small (MOVIES_URL), ratings.csv
                                           -> data/movies/ratings.pkl

The raw files are not kept.  With --raw-dir DIR they are read from DIR instead of being downloaded (files named as on
the source: LR_FILES[name] for LR, ratings.csv for movies), e.g. when the download fails.
"""

import argparse
import bz2
import io
import os
import pickle
import ssl
import subprocess
import urllib.error
import urllib.request
import zipfile

import numpy as np
import scipy.sparse as sp

import config

# Sources of the real data
LIBSVM_URL = 'https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/'
MOVIES_URL = 'https://files.grouplens.org/datasets/movielens/ml-latest-small.zip'

# LR: file of each dataset in LIBSVM_URL (training set; .bz2 decompressed).  None: not available there any more,
# rebuilt from scikit-learn (rcv1, read_rcv1_binary).
LR_FILES = {
    'a1a': 'a1a', 'a9a': 'a9a', 'australian': 'australian', 'breast-cancer': 'breast-cancer', 'cod-rna': 'cod-rna',
    'colon-cancer': 'colon-cancer.bz2', 'diabetes': 'diabetes', 'duke': 'duke.bz2', 'germannumer': 'german.numer',
    'gisette': 'gisette_scale.bz2', 'heart': 'heart', 'ijcnn1': 'ijcnn1.bz2', 'ionosphere': 'ionosphere_scale',
    'leu': 'leu.bz2', 'madelon': 'madelon', 'mushrooms': 'mushrooms', 'phishing': 'phishing', 'rcv1': None,
    'real-sim': 'real-sim.bz2', 'sonar': 'sonar_scale', 'splice': 'splice_scale', 'svmguide3': 'svmguide3',
    'w1a': 'w1a', 'w8a': 'w8a',
}

# MC: |Omega| = rho * r (2n - r) observed entries (rho = oversampling ratio, r(2n - r) = dimension of the n x n
# matrices of rank r); only the triples with r <= MC_MAX_RANK_FRAC * n and |Omega| <= MC_MAX_OBS_FRAC * n^2 (mc_specs).
MC_MAX_RANK_FRAC = 0.1
MC_MAX_OBS_FRAC = 1 / 3

# Columns (0-based, as read from the LIBSVM file) that are not features and are removed.
# breast-cancer: column 0 is the sample code number of the UCI Wisconsin data (values ~1e6-1e7).
LR_DROP_COLUMNS = {'breast-cancer': [0]}


def _save(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as fh:
        pickle.dump(obj, fh, pickle.HIGHEST_PROTOCOL)


# ----------------------------------------------------------------------
# QP
# ----------------------------------------------------------------------

def make_random_psd_matrix(size, ncond, rng):
    """
    Y D Y with Y = I - tau y y^T (tau = 2/||y||^2) a random Householder reflection, y uniform in [-1, 1]^n, and
    D = diag of log-spaced eigenvalues in [1, ncond].  Expanded in O(n^2):
        Y D Y = D - tau (y (D y)^T + (D y) y^T) + tau^2 (y^T D y) y y^T.
    """
    y = rng.uniform(low=-1, high=1, size=size)
    d = np.exp(np.arange(size) / (size - 1) * np.log(ncond))
    tau = 2.0 / np.dot(y, y)
    dy = d * y
    Q = np.multiply.outer(y, dy)
    Q += Q.T
    Q *= -tau
    Q += (tau * tau * np.dot(y, dy)) * np.multiply.outer(y, y)
    Q[np.diag_indices(size)] += d
    return Q


def qp_data(n, cond, i, seed=0):
    """Q (n x n, eigenvalues log-spaced in [1, cond]) and c uniform in [-1, 1]^n of the QP instance (n, cond, i)."""
    rng = np.random.RandomState([seed, n, cond, i])
    Q = make_random_psd_matrix(n, cond, rng)
    c = rng.uniform(low=-1, high=1, size=n)
    return Q, c


# ----------------------------------------------------------------------
# MC
# ----------------------------------------------------------------------

def mc_name(size, rank, rho):
    return 'MC_{}_{}_os{}'.format(size, rank, rho)


def mc_n_obs(size, rank, rho):
    """Number of observed entries: rho times the dimension r (2n - r) of the rank-r matrices."""
    return int(round(rho * rank * (2 * size - rank)))


def mc_specs(sizes, ranks, rhos):
    """Feasible (n, r, rho): r <= MC_MAX_RANK_FRAC n (the rank constraint is really low-dimensional) and
    |Omega| <= MC_MAX_OBS_FRAC n^2 (an incomplete matrix)."""
    return [(n, r, rho) for n in sizes for r in ranks for rho in rhos
            if r <= MC_MAX_RANK_FRAC * n and mc_n_obs(n, r, rho) <= MC_MAX_OBS_FRAC * n * n]


def mc_data(size, rank, rho, seed=0):
    """
    sign(U V^T) with U, V uniform in [-1, 1]^{n x r}, observed on |Omega| = rho r (2n - r) entries drawn uniformly
    without replacement, as a sparse matrix (0 = missing).  Random state RandomState([seed, n, r, rho]).
    """
    rng = np.random.RandomState([seed, size, rank, rho])
    U = rng.uniform(low=-1, high=1, size=(size, rank))
    V = rng.uniform(low=-1, high=1, size=(size, rank))
    n_obs = mc_n_obs(size, rank, rho)
    idx = np.sort(rng.choice(size * size, n_obs, replace=False))
    rows, cols = np.unravel_index(idx, (size, size))
    vals = np.sign(np.einsum('ij,ij->i', U[rows], V[cols]))
    vals[vals == 0] = 1
    return sp.csr_matrix((vals.astype(np.int8), (rows, cols)), shape=(size, size))


# ----------------------------------------------------------------------
# Download
# ----------------------------------------------------------------------

def download(url):
    """
    Content of url.  First urllib, with the CA bundle of certifi if installed (the certificate chain of some servers,
    e.g. files.grouplens.org, is not in the default store of Python on Windows); if it fails, curl, which uses the
    TLS library of the system (Python >= 3.13 rejects the certificate of www.csie.ntu.edu.tw in its strict mode).
    """
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = None
    print('downloading {}'.format(url), flush=True)
    try:
        with urllib.request.urlopen(url, context=ctx, timeout=600) as resp:
            return resp.read()
    except (urllib.error.URLError, OSError) as err:
        urllib_err = err
    try:
        return subprocess.run(['curl', '-sSfL', url], capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as err:
        curl_err = getattr(err, 'stderr', None) or str(err)
        if isinstance(curl_err, bytes):
            curl_err = curl_err.decode(errors='replace').strip()
        raise RuntimeError('download of {} failed (urllib: {}; curl: {}).  Download the file manually and pass its '
                           'folder with --raw-dir'.format(url, urllib_err, curl_err)) from None


def raw_file(fname, url, raw_dir=None):
    """Bytes of the raw file fname: from raw_dir if given, otherwise downloaded from url."""
    if raw_dir is not None:
        with open(os.path.join(raw_dir, fname), 'rb') as fh:
            return fh.read()
    return download(url)


# ----------------------------------------------------------------------
# LR (real data)
# ----------------------------------------------------------------------

def read_rcv1_binary():
    """
    rcv1.binary of LIBSVM (training set, 20242 x 47236) from sklearn.datasets.fetch_rcv1 (RCV1-v2, Lewis et al. 2004,
    same tf-idf features, cached by scikit-learn):  training split of LYRL2004, +1 for the categories CCAT, ECAT,
    -1 for GCAT, MCAT, documents in both groups (or in none) removed.  Identical to the LIBSVM file.
    """
    from sklearn.datasets import fetch_rcv1
    data = fetch_rcv1(subset='train')
    names = list(data.target_names)
    T = data.target.tocsc()

    def in_group(cats):
        return np.asarray(T[:, [names.index(c) for c in cats]].sum(axis=1)).ravel() > 0

    pos, neg = in_group(['CCAT', 'ECAT']), in_group(['GCAT', 'MCAT'])
    keep = pos ^ neg
    return sp.csr_matrix(data.data[keep]), np.where(pos[keep], 1, -1)


def read_lr_dataset(name, raw_dir=None):
    """LIBSVM dataset `name` (LR_FILES), labels mapped to {-1, +1} (largest label -> +1)."""
    from sklearn.datasets import load_svmlight_file
    if name not in LR_FILES:
        raise ValueError('unknown LR dataset {} (known: {})'.format(name, sorted(LR_FILES)))
    fname = LR_FILES[name]
    if fname is None:
        X, y = read_rcv1_binary()
    else:
        raw = raw_file(fname, LIBSVM_URL + fname, raw_dir)
        if fname.endswith('.bz2'):
            raw = bz2.decompress(raw)
        X, y = load_svmlight_file(io.BytesIO(raw))
    y = np.asarray(y, dtype=float)
    y = np.where(y == y.max(), 1, -1)
    return X, y


def scale_lr_features(X, drop=()):
    """
    Scales each feature as LIBSVM's svm-scale and removes the useless columns:
      - the columns in `drop` (identifiers, not features) and the constant columns are removed;
      - dense datasets (more than half of the entries nonzero) are mapped column by column to [-1, 1];
      - sparse datasets are divided column by column by the maximum absolute value (zeros stay zeros).
    Returns the scaled csr matrix and a dict with  x_scaled[:, j] = (x[:, keep[j]] - shift[j]) / scale[j].
    """
    X = sp.csc_matrix(X, dtype=float)
    n, p = X.shape
    xmax = np.asarray(X.max(axis=0).todense()).ravel()
    xmin = np.asarray(X.min(axis=0).todense()).ravel()

    keep = np.ones(p, dtype=bool)
    keep[list(drop)] = False
    keep &= (xmax > xmin)

    dense = X.nnz > 0.5 * n * p
    if dense:
        shift = 0.5 * (xmax + xmin)
        scale = 0.5 * (xmax - xmin)
    else:
        shift = np.zeros(p)
        scale = np.maximum(np.abs(xmax), np.abs(xmin))

    idx = np.flatnonzero(keep)
    Xk = X[:, idx]
    if dense:
        Xs = sp.csr_matrix((Xk.toarray() - shift[idx]) / scale[idx])
    else:
        Xs = sp.csr_matrix(Xk @ sp.diags(1.0 / scale[idx]))

    info = {'keep': idx, 'shift': shift[idx], 'scale': scale[idx], 'dense': dense,
            'dropped': np.flatnonzero(~keep), 'original_shape': (n, p)}
    return Xs, info


def generate_LR_problem(name, raw_dir=None):
    X, y = read_lr_dataset(name, raw_dir)
    X, info = scale_lr_features(X, drop=LR_DROP_COLUMNS.get(name, ()))
    print('{}: dense = {}, removed columns = {}, shape = {}'.format(name, info['dense'], list(info['dropped']),
                                                                   X.shape))
    _save({'X': X, 'y': y, 'scaling': info}, os.path.join(config.DATA_DIR, 'LR', 'LR_{}.pkl'.format(name)))


def generate_LR_benchmark(names=None, raw_dir=None):
    for name in names or config.LR_DATASETS:
        generate_LR_problem(name, raw_dir)


# ----------------------------------------------------------------------
# movies (real data)
# ----------------------------------------------------------------------

def read_movies_ratings(raw_dir=None):
    """Lines of ratings.csv of MovieLens ml-latest-small: raw_dir/ratings.csv, or from the zip file of MOVIES_URL."""
    if raw_dir is not None:
        raw = raw_file('ratings.csv', None, raw_dir)
    else:
        with zipfile.ZipFile(io.BytesIO(download(MOVIES_URL))) as zf:
            raw = zf.read('ml-latest-small/ratings.csv')
    return raw.decode('utf-8').splitlines()


def generate_movies_benchmark(threshold=3.0, raw_dir=None):
    """
    ratings.csv (columns userId,movieId,rating,timestamp)  ->  sparse users x movies matrix with +1
    (rating >= threshold) and -1 (rating < threshold) on the observed entries.
    """
    lines = read_movies_ratings(raw_dir)
    if len(lines[0].split(',')) < 3:
        raise ValueError('invalid CSV header in ratings.csv')
    user_to_idx, movie_to_idx = {}, {}
    rows, cols, vals = [], [], []
    for line in lines[1:]:
        parts = line.strip().split(',')
        if len(parts) < 3:
            continue
        try:
            user_id, movie_id, rating = int(parts[0]), int(parts[1]), float(parts[2])
        except ValueError:
            continue
        rows.append(user_to_idx.setdefault(user_id, len(user_to_idx)))
        cols.append(movie_to_idx.setdefault(movie_id, len(movie_to_idx)))
        vals.append(1 if rating >= threshold else -1)

    X = sp.csr_matrix((vals, (rows, cols)), shape=(len(user_to_idx), len(movie_to_idx)), dtype=np.int8)
    P = {'X': X, 'threshold': threshold, 'user_to_idx': user_to_idx, 'movie_to_idx': movie_to_idx}
    _save(P, os.path.join(config.DATA_DIR, 'movies', 'ratings.pkl'))
    print('ratings: shape = {}, nnz = {}'.format(X.shape, X.nnz))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Builds the data files of the real benchmarks (LR, movies).')
    parser.add_argument('benchmark', choices=('LR', 'movies'))
    parser.add_argument('names', nargs='*', help='LR: datasets to build (default: all of config.LR_DATASETS)')
    parser.add_argument('--raw-dir', help='read the raw files from this folder instead of downloading them')
    args = parser.parse_args()
    if args.benchmark == 'LR':
        generate_LR_benchmark(args.names, args.raw_dir)
    else:
        if args.names:
            parser.error('movies takes no dataset names')
        generate_movies_benchmark(raw_dir=args.raw_dir)
