import numpy as np
import pickle
import scipy.sparse as sp
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import itertools
import os
from sklearn.datasets import load_svmlight_file

def sigmoid(z):
    '''Numerically stable sigmoid function.
    For large positive z the exp(-z) term is safe;
    for large negative z we compute exp(z)/(1+exp(z)) to avoid overflow.'''

    # use float array
    z = np.array(z, dtype=float)
    
    out = np.empty_like(z)
    # positive entries
    pos = z >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    # when z is negative, exp(-z) can overflow; use alternative form
    out[neg] = np.exp(z[neg]) / (1.0 + np.exp(z[neg]))
    
    return out



def read_lr_dataset(problem):
    f = 'problems_LR_txt/{}.txt'.format(problem)
    data = load_svmlight_file(f)
    X = data[0]
    y = np.array(data[1], dtype=float)
    y_max = y.max()
    y = np.where(y == y_max, 1, -1)
    print(X[:10,:10])
    print(y[:10])
    print(X.shape)
    print(y.shape)
    return X, y

def read_movies_dataset(problem, threshold=3.0, save_pkl=True):
    '''
    Read a movie-rating CSV file and build a sparse binary matrix.

    The input file is expected to contain at least the columns
    userId,movieId,rating,timestamp. Ratings greater than or equal to
    ``threshold`` are mapped to +1, all the others to -1.

    The returned matrix has one row per user and one column per movie.
    Only observed ratings are stored, so missing entries are implicit zeros
    in the sparse matrix.
    '''

    path = 'problems_movies_csv/{}.csv'.format(problem)
    if not os.path.exists(path):
        raise FileNotFoundError('movie dataset not found: {}'.format(path))

    with open(path, 'r', encoding='utf-8') as f:
        header = f.readline().strip().split(',')
        if len(header) < 3:
            raise ValueError('invalid CSV header in {}'.format(path))

        user_to_idx = {}
        movie_to_idx = {}
        rows = []
        cols = []
        vals = []

        for line in f:
            line = line.strip()
            if not line:
                continue

            parts = line.split(',')
            if len(parts) < 3:
                continue

            try:
                user_id = int(parts[0])
                movie_id = int(parts[1])
                rating = float(parts[2])
            except ValueError:
                continue

            if user_id not in user_to_idx:
                user_to_idx[user_id] = len(user_to_idx)
            if movie_id not in movie_to_idx:
                movie_to_idx[movie_id] = len(movie_to_idx)

            row_idx = user_to_idx[user_id]
            col_idx = movie_to_idx[movie_id]
            value = 1 if rating >= threshold else -1

            rows.append(row_idx)
            cols.append(col_idx)
            vals.append(value)

    n_users = len(user_to_idx)
    n_movies = len(movie_to_idx)
    X = sp.csr_matrix((vals, (rows, cols)), shape=(n_users, n_movies), dtype=np.int8)

    P = {
        'X': X,
        'threshold': threshold,
        'user_to_idx': user_to_idx,
        'movie_to_idx': movie_to_idx,
        'idx_to_user': {idx: user for user, idx in user_to_idx.items()},
        'idx_to_movie': {idx: movie for movie, idx in movie_to_idx.items()},
    }

    if save_pkl:
        out_path = 'problems_movies/{}.pkl'.format(problem)
        with open(out_path, 'wb') as output:
            pickle.dump(P, output, pickle.HIGHEST_PROTOCOL)

    print(X.shape)
    print('nnz = {}'.format(X.nnz))
    return X, P

def generate_movies_benchmark():
    '''generate benchmark of movie rating datasets'''
    
    for problem in ['ratings']:
        read_movies_dataset(problem)


def generate_lr_benchmark():
    
    for problem in ['mushrooms','a1a','a9a','w1a','w8a','phishing','gisette','splice','sonar','madelon','australian','breast-cancer','cod-rna','diabetes','germannumer','heart','ionosphere','svmguide3','duke','colon-cancer', 'ijcnn1', 'leu', 'rcv1', 'real-sim']:
        generate_lr_problem(problem)


def generate_lr_problem(problem):
    print(problem)
    
    [X,y] = read_lr_dataset(problem)
    P = {'X': X, 'y':y}
    with open('problems_LR/LR_{}.pkl'.format(problem), 'wb') as output:
            pickle.dump(P, output, pickle.HIGHEST_PROTOCOL)


def load_lr_problem(path):
    '''load previously saved lr problem (pickle format)'''
    
    P = pickle.load(open(path, "rb"))
    return P['X'], P['y']





def make_random_psd_matrix(size, ncond=None, eigenvalues=None):
    '''generate random positve semidefinite matrix given desired condition number 
    or eigenvalues '''
    
    y = np.random.uniform(low=-1, high=1, size=(size,1))
    if ncond:
        ncond_ = np.log(ncond)
        d = np.array([np.exp((i)/(size-1)*ncond_) for i in range(size)])
    elif eigenvalues:
        d = np.array(eigenvalues)
    D = np.diag(d)
    Y = np.identity(size) - 2/(np.linalg.norm(y)**2)*(y@y.T)
    return Y@D@Y


def generate_QP_benchmark():
    '''generate benchmark of sparse QP problems'''
    
    for n in [10, 100, 500, 1000, 5000, 10000]:
        for size in [50, 100, 200, 500, 1000]:
            for i in range(10):
                generate_QP_problem(size, '{}'.format(i), ncond=n)


def generate_QP_problem(size, idf, ncond=1):
    '''generate random QP problem given size and condition number of Hessian matrix'''
    
    Q = make_random_psd_matrix(size, ncond=ncond)
    c = np.random.uniform(low=-1, high=1, size=size)
    P = {'Q': Q, 'c':c}
    with open('problems_prova/QP_{}_{}_{}.pkl'.format(size,ncond,idf), 'wb') as output:
            pickle.dump(P, output, pickle.HIGHEST_PROTOCOL)
            
def load_QP_problem(path):
    '''load previously saved QP problem (pickle format)'''
    
    P = pickle.load(open(path, "rb"))
    return P['Q'], P['c']




def generate_MC_benchmark():
    '''generate benchmark of sparse MC problems'''
    
    for n in [50, 100, 200, 500, 1000, 2000]:
        for r in [2, 3, 5, 10, 20]:
            for p in [1, 2, 5, 10, 20]:
                generate_MC_problem(n, p, r)


def generate_MC_problem(size, perc, rank):
    '''generate random Matrix Completion problem given size and rank'''
    U = np.random.uniform(low=-1, high=1, size=(size, rank))
    V = np.random.uniform(low=-1, high=1, size=(size, rank))
    M = U @ V.T
    M = np.sign(M) # binary matrix with entries in {-1,1}
    # Mask: observe roughly perc% of the entries
    mask = np.random.rand(size, size) < perc/100
    M_observed = M * mask
    # Unknown entries are represented by zeros (or NaN)
    M_observed[~mask] = 0
    P = {'X': M_observed, 'r': rank}
    with open('problems_MC/MC_{}_{}_{}.pkl'.format(size, rank, perc), 'wb') as output:
            pickle.dump(P, output, pickle.HIGHEST_PROTOCOL)
            
def load_MC_problem(path):
    '''load previously saved Matrix Completion problem (pickle format)'''
    
    P = pickle.load(open(path, "rb"))
    return P['X'], P['r']





def make_perf_profile(scores, max_tau=100, step=0.01, labels=None, metric_name='runtime'):
    '''plot performance profiles of scores (a list of metric values for each considered algorithm);
    max_tau and step denote the scale and the stepsizes on the x axis'''
    
    n_solv = len(scores)
    n_probs = len(scores[0])

    taus = [x * step for x in range(int(1/step), int(max_tau*(1/step)))]




    if not labels:
        labels = ['']*n_solv

    perfs = []
    for i in range(n_solv):
        perfs.append({})

        for tau in taus:
            perfs[i][tau] = 0

    counted = 0
    for j in range(n_probs):
        if all(np.isinf(scores[i][j]) for i in range(n_solv)):
            continue

        ref = min([scores[i][j] for i in range(n_solv)])
        for tau in taus:
            for i in range(n_solv):
                if(scores[i][j]/ref <= tau):
                    perfs[i][tau] += 1

    for tau in taus:
        for i in range(n_solv):
            perfs[i][tau] /= n_probs

    print('Metric: {}'.format(metric_name))
    for i in range(n_solv):
        print('{} wins {} times'.format(labels[i], perfs[i][taus[0]]))



    f, ax = plt.subplots(1,1)
    ax.set_xlim([1,max_tau])
    ax.set_ylim([-0.05,1.05])

    plt.xscale('log')
    ax.yaxis.set_ticks_position('left')
    ax.xaxis.set_ticks_position('bottom')
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())

    linestyles = ['--', '-.', ':']
    markers = ['^', 'o',  's', '+', 'x', 'd', 'v', '<', '>']
    markers_cycler = itertools.cycle(markers)
    linestyle_cycler = itertools.cycle(linestyles)

    ax.set_xlabel('performance ratio - {}'.format(metric_name), fontsize=13)
    ax.set_ylabel('fraction of problems', fontsize=13)


    for i in range(n_solv):
        lists = sorted(perfs[i].items()) # sorted by key, return a list of tuples
        x, y = zip(*lists,)

        ax.plot(x,y,next(markers_cycler), markersize=8,
                    markevery=0.15, linestyle=next(linestyle_cycler),label=labels[i])


    plt.legend(loc=4)
    f.savefig('pp_{}.pdf'.format(metric_name))


def make_fval_profile(scores, max_tau=100, step=0.01, labels=None, metric_name='f_val'):
    '''plot cumulative distribution of absolute distance from optimum for group of solvers
    on problems benchmark; scores scores contains a list of metric values for each considered algorithm;
    max_tau and step denote the scale and the stepsizes on the x axis'''
    
    n_solv = len(scores)
    n_probs = len(scores[0])

    taus = [x * step for x in range(int(max_tau*(1/step)))]




    if not labels:
        labels = ['']*n_solv

    perfs = []
    for i in range(n_solv):
        perfs.append({})

        for tau in taus:
            perfs[i][tau] = 0

    counted = 0
    for j in range(n_probs):
        if all(np.isinf(scores[i][j]) for i in range(n_solv)):
            continue
        
        ref = min([scores[i][j] for i in range(n_solv)])
        for tau in taus:
            for i in range(n_solv):
                if(np.abs(scores[i][j]-ref)/np.abs(ref) <= tau):
                    perfs[i][tau] += 1

    for tau in taus:
        for i in range(n_solv):
            perfs[i][tau] /= n_probs

    for i in range(n_solv):
        print('{} wins {} times'.format(labels[i], perfs[i][taus[0]]))



    f, ax = plt.subplots(1,1)
    ax.set_xlim([0.01,max_tau])
    ax.set_ylim([-0.05,1.05])

    plt.xscale('log')
    ax.yaxis.set_ticks_position('left')
    ax.xaxis.set_ticks_position('bottom')
    ax.set_xticks([0.05, 0.1,  0.5,  1, 5, 10, 50])
    ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())

    linestyles = ['--', '-.', ':']
    markers = ['^', 'o',  's', '+', 'x', 'd', 'v', '<', '>']
    markers_cycler = itertools.cycle(markers)
    linestyle_cycler = itertools.cycle(linestyles)

    ax.set_xlabel('t', fontsize=13)
    ax.set_ylabel('p(rel_gap)<t', fontsize=13)


    for i in range(n_solv):
        if labels[i] == 'MIP':
            continue
        else:
            lists = sorted(perfs[i].items()) # sorted by key, return a list of tuples
            x, y = zip(*lists,)

            ax.plot(x,y,next(markers_cycler), markersize=8,
                    markevery=0.15, linestyle=next(linestyle_cycler),label=labels[i])


    plt.legend(loc=4)
    f.savefig('pp_{}.pdf'.format(metric_name))



#generate_lr_benchmark()
#generate_movies_benchmark()
#generate_MC_benchmark()
#generate_QP_benchmark()