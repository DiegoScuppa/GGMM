
import itertools

import numpy as np
from Solvers import Solver
from Problems import OneBitMatrixCompletion, SparseLogisticRegression, SparseQuadraticProblem
from utils import  make_perf_profile, make_fval_profile
import os
import pickle

#choose the following two parameters, and then run the code

use_panoc = True #True or False if you want to compare with the modified version of PANOC+
problem = 'QP' # select the class of problems: 'QP', 'LR', 'MC', 'movies'

#Note that for 'movies' only one problem is considered, so the performance profiles are not meaningful, 
#so they are not plotted. Instead, the function value and stopping criterion as a function of time are plotted.


# function to test the three solvers on the quadratic problems (QP)

def test_QP():
    
    res_list = []

    if use_panoc:
        res_header = ('filename', 'pgm_flag', 'pgm_val', 'pgm_time', 'pgm_iters', 'pgm_inner_iters', 'ggmm_flag', 'ggmm_val', 'ggmm_time', 'ggmm_iters', 'ggmm_inner_iters', 'panoc_flag', 'panoc_val', 'panoc_time', 'panoc_iters', 'panoc_inner_iters')
    else:
        res_header = ('filename', 'pgm_flag', 'pgm_val', 'pgm_time', 'pgm_iters', 'pgm_inner_iters', 'ggmm_flag', 'ggmm_val', 'ggmm_time', 'ggmm_iters', 'ggmm_inner_iters')
    
    D = {'header':res_header}
    
    
    for filename in os.listdir('problems_QP/'):
        
        
        P_data = pickle.load(open('problems_QP/'+filename, "rb"))

        Q, c = P_data['Q'], P_data['c']

        s = int(len(c) / 10)

        P = SparseQuadraticProblem(s=s, Q=Q, c=c)

        pgm = Solver(problem=P, type='cardinality', momentum=False)
        ggmm = Solver(problem=P, type='cardinality')
        if use_panoc:
            panoc = Solver(problem=P, type='cardinality', panoc=True)
    
        print('=================')
        print('Problem {}, s={}'.format(filename,s))
        print('=================')
        print('pgm')
        dict_pgm = pgm.solve()
        print('=================')
        print('ggmm')
        dict_ggmm = ggmm.solve()
        if use_panoc:
            print('=================')
            print('panoc+')
            dict_panoc = panoc.solve()
        print('=================')
        if use_panoc:
            data = (filename+str(s), dict_pgm['flag'], dict_pgm['f'], dict_pgm['t'], dict_pgm['iters'], dict_pgm['inner_iters'], dict_ggmm['flag'], dict_ggmm['f'], dict_ggmm['t'], dict_ggmm['iters'], dict_ggmm['inner_iters'], dict_panoc['flag'], dict_panoc['f'], dict_panoc['t'], dict_panoc['iters'], dict_panoc['inner_iters'])
        else:
            data = (filename+str(s), dict_pgm['flag'], dict_pgm['f'], dict_pgm['t'], dict_pgm['iters'], dict_pgm['inner_iters'], dict_ggmm['flag'], dict_ggmm['f'], dict_ggmm['t'], dict_ggmm['iters'], dict_ggmm['inner_iters'])
        res_list.append(data)
    

    D['data'] = res_list
    
    with open('results_QP.pkl', 'wb') as output:
        pickle.dump(D, output, pickle.HIGHEST_PROTOCOL)


# function to test the three solvers on the logistic regression problems (LR)

def test_LR():
    
    res_list = []
    
    if use_panoc:
        res_header = ('filename', 'pgm_flag', 'pgm_val', 'pgm_time', 'pgm_iters', 'pgm_inner_iters', 'ggmm_flag', 'ggmm_val', 'ggmm_time', 'ggmm_iters', 'ggmm_inner_iters', 'panoc_flag', 'panoc_val', 'panoc_time', 'panoc_iters', 'panoc_inner_iters')
    else:
        res_header = ('filename', 'pgm_flag', 'pgm_val', 'pgm_time', 'pgm_iters', 'pgm_inner_iters', 'ggmm_flag', 'ggmm_val', 'ggmm_time', 'ggmm_iters', 'ggmm_inner_iters')
    
    D = {'header':res_header}
    
    for filename in os.listdir('problems_LR/'):
        print(filename)
        P_data = pickle.load(open('problems_LR/'+filename, "rb"))

        X, y = P_data['X'], P_data['y']
        n = X.shape[1]

        for s in range(3,9):

            P = SparseLogisticRegression(s=s, X=X, y=y)
            
            pgm = Solver(problem=P, type='cardinality', momentum=False)
            ggmm = Solver(problem=P, type='cardinality')
            if use_panoc:
                panoc = Solver(problem=P, type='cardinality', panoc=True)
        
            print('=================')
            print('Problem {}, s={}'.format(filename,s))
            print('=================')
            print('pgm')
            dict_pgm = pgm.solve()
            print('=================')
            print('ggmm')
            dict_ggmm = ggmm.solve()
            if use_panoc:
                print('=================')
                print('panoc+')
                dict_panoc = panoc.solve()
            print('=================')
            if use_panoc:
                data = (filename+str(s), dict_pgm['flag'], dict_pgm['f'], dict_pgm['t'], dict_pgm['iters'], dict_pgm['inner_iters'], dict_ggmm['flag'], dict_ggmm['f'], dict_ggmm['t'], dict_ggmm['iters'], dict_ggmm['inner_iters'], dict_panoc['flag'], dict_panoc['f'], dict_panoc['t'], dict_panoc['iters'], dict_panoc['inner_iters'])
            else:
                data = (filename+str(s), dict_pgm['flag'], dict_pgm['f'], dict_pgm['t'], dict_pgm['iters'], dict_pgm['inner_iters'], dict_ggmm['flag'], dict_ggmm['f'], dict_ggmm['t'], dict_ggmm['iters'], dict_ggmm['inner_iters'])
            res_list.append(data)
        
    D['data'] = res_list
    
    with open('results_LR.pkl', 'wb') as output:
        pickle.dump(D, output, pickle.HIGHEST_PROTOCOL)


# function to test the three solvers on the low rank matrix completion problems (MC)

def test_MC():
    
    res_list = []
    
    if use_panoc:
        res_header = ('filename', 'pgm_flag', 'pgm_val', 'pgm_time', 'pgm_iters', 'pgm_inner_iters', 'ggmm_flag', 'ggmm_val', 'ggmm_time', 'ggmm_iters', 'ggmm_inner_iters', 'panoc_flag', 'panoc_val', 'panoc_time', 'panoc_iters', 'panoc_inner_iters')
    else:
        res_header = ('filename', 'pgm_flag', 'pgm_val', 'pgm_time', 'pgm_iters', 'pgm_inner_iters', 'ggmm_flag', 'ggmm_val', 'ggmm_time', 'ggmm_iters', 'ggmm_inner_iters')
    
    D = {'header':res_header}

    for filename in os.listdir('problems_MC/'):
        
        P_data = pickle.load(open('problems_MC/'+filename, "rb"))
        P = OneBitMatrixCompletion(s=P_data['r'], Y=P_data)
        tol = 1e-5
        pgm = Solver(problem=P, type='matrix', tol=tol, momentum=False)
        ggmm = Solver(problem=P, type='matrix', tol=tol)
        if use_panoc:
            panoc = Solver(problem=P, type='matrix', tol=tol, panoc=True)
    
        print('=================')
        print('Problem {}'.format(filename))
        print('=================')
        print('pgm')
        dict_pgm = pgm.solve()
        print('=================')
        print('ggmm')
        dict_ggmm = ggmm.solve()
        if use_panoc:
            print('=================')
            print('panoc+')
            dict_panoc = panoc.solve()
        print('=================')
        if use_panoc:
            data = (filename, dict_pgm['flag'], dict_pgm['f'], dict_pgm['t'], dict_pgm['iters'], dict_pgm['inner_iters'], dict_ggmm['flag'], dict_ggmm['f'], dict_ggmm['t'], dict_ggmm['iters'], dict_ggmm['inner_iters'], dict_panoc['flag'], dict_panoc['f'], dict_panoc['t'], dict_panoc['iters'], dict_panoc['inner_iters'])
        else:
            data = (filename, dict_pgm['flag'], dict_pgm['f'], dict_pgm['t'], dict_pgm['iters'], dict_pgm['inner_iters'], dict_ggmm['flag'], dict_ggmm['f'], dict_ggmm['t'], dict_ggmm['iters'], dict_ggmm['inner_iters'])
        res_list.append(data)
    D['data'] = res_list
    
    with open('results_MC.pkl', 'wb') as output:
        pickle.dump(D, output, pickle.HIGHEST_PROTOCOL)


# function to test the three solvers on the low rank matrix completion real problem (movielens)
    
def test_movies():
    
    res_list = []
    
    if use_panoc:
        res_header = ('filename', 'pgm_flag', 'pgm_val', 'pgm_time', 'pgm_iters', 'pgm_inner_iters', 'ggmm_flag', 'ggmm_val', 'ggmm_time', 'ggmm_iters', 'ggmm_inner_iters', 'panoc_flag', 'panoc_val', 'panoc_time', 'panoc_iters', 'panoc_inner_iters')
    else:
        res_header = ('filename', 'pgm_flag', 'pgm_val', 'pgm_time', 'pgm_iters', 'pgm_inner_iters', 'ggmm_flag', 'ggmm_val', 'ggmm_time', 'ggmm_iters', 'ggmm_inner_iters')
    
    D = {'header':res_header}

    P_data = pickle.load(open('problems_movies/ratings.pkl', "rb"))
    P = OneBitMatrixCompletion(s=5, Y=P_data)
    tol = 1e-5
    timelimit = 3600
    pgm = Solver(problem=P, type='matrix', tol=tol, momentum=False, timelimit=timelimit, store=True)
    ggmm = Solver(problem=P, type='matrix', tol=tol, timelimit=timelimit, store=True)
    if use_panoc:
        panoc = Solver(problem=P, type='matrix', tol=tol, panoc=True, timelimit=timelimit, store=True)

    print('=================')
    print('Problem ratings')
    print('=================')
    print('pgm')
    dict_pgm = pgm.solve()
    print('=================')
    print('ggmm')
    dict_ggmm = ggmm.solve()
    if use_panoc:
        print('=================')
        print('panoc+')
        dict_panoc = panoc.solve()
    print('=================')
    if use_panoc:
        data = ('ratings', dict_pgm['flag'], dict_pgm['f'], dict_pgm['t'], dict_pgm['iters'], dict_pgm['inner_iters'], dict_ggmm['flag'], dict_ggmm['f'], dict_ggmm['t'], dict_ggmm['iters'], dict_ggmm['inner_iters'], dict_panoc['flag'], dict_panoc['f'], dict_panoc['t'], dict_panoc['iters'], dict_panoc['inner_iters'])
    else:
        data = ('ratings', dict_pgm['flag'], dict_pgm['f'], dict_pgm['t'], dict_pgm['iters'], dict_pgm['inner_iters'], dict_ggmm['flag'], dict_ggmm['f'], dict_ggmm['t'], dict_ggmm['iters'], dict_ggmm['inner_iters'])
    res_list.append(data)
    D['data'] = res_list

    if use_panoc:
        M = [pgm.tt,pgm.ff,pgm.nn,ggmm.tt,ggmm.ff,ggmm.nn,panoc.tt,panoc.ff,panoc.nn]
    else:
        M = [pgm.tt,pgm.ff,pgm.nn,ggmm.tt,ggmm.ff,ggmm.nn]

    with open('results_movies.pkl', 'wb') as output:
        pickle.dump(D, output, pickle.HIGHEST_PROTOCOL)

    # store the function value and stopping criterion as a function of time for plotting
    with open('store_movies.pkl', 'wb') as output:
        pickle.dump(M, output, pickle.HIGHEST_PROTOCOL)







def perf_prof_ccqp(metric,problem):
    '''extract performance profiles'''
    
    D = pickle.load(open('results_'+problem+'.pkl', "rb"))

    results = D['data']
    pgm = []
    ggmm = []
    panoc = []

    labels = ['pgm', 'ggmm', 'p+'] if use_panoc else ['pgm', 'ggmm'] 

    

    if metric == 'f_evals':
        for d in results:
            pgm.append(d[5]+1) if d[1] == 0 else pgm.append(np.inf)
            ggmm.append(d[10]+1) if d[6] == 0 else ggmm.append(np.inf)
            if use_panoc:
                panoc.append(2*d[15]) if d[11] == 0 else panoc.append(np.inf)
    
    else:
        if metric == 'runtime':
            i = 3
        elif metric == 'f_val':
            i = 2
        elif metric == 'iters':
            i = 4
        elif metric == 'inner_iters':
            i = 5

        for d in results:
            pgm.append(d[i]) if d[1] == 0 else pgm.append(np.inf)
            ggmm.append(d[i+5]) if d[6] == 0 else ggmm.append(np.inf)
            if use_panoc:
                panoc.append(d[i+10]) if d[11] == 0 else panoc.append(np.inf)
        

    scores = [pgm, ggmm, panoc] if use_panoc else [pgm, ggmm]

    if metric == 'f_val':
        make_fval_profile(scores, labels=labels, metric_name=metric, max_tau=50)
    else:
        make_perf_profile(scores, labels=labels, metric_name=metric, max_tau=100)


def count_flag(problem):
    '''extract statistics on flags'''
    
    D = pickle.load(open('results_'+problem+'.pkl', "rb"))

    results = D['data']
    cont = np.zeros((4,3)) if use_panoc else np.zeros((4,2))

    for d in results:
        cont[d[1],0] += 1
        cont[d[6],1] += 1
        if use_panoc:
            cont[d[11],2] += 1
    print('Convergence:\t pgm: {},\t ggmm: {},\t panoc: {}'.format(int(cont[0,0]), int(cont[0,1]), int(cont[0,2])) if use_panoc else 'Convergence:\t pgm: {},\t ggmm: {}'.format(int(cont[0,0]), int(cont[0,1])))
    print('max time:\t pgm: {},\t ggmm: {},\t panoc: {}'.format(int(cont[1,0]), int(cont[1,1]), int(cont[1,2])) if use_panoc else 'max time:\t pgm: {},\t ggmm: {}'.format(int(cont[1,0]), int(cont[1,1])))
    print('max iter:\t pgm: {},\t ggmm: {},\t panoc: {}'.format(int(cont[2,0]), int(cont[2,1]), int(cont[2,2])) if use_panoc else 'max iterations:\t pgm: {},\t ggmm: {}'.format(int(cont[2,0]), int(cont[2,1])))
    print('min stepsize:\t pgm: {},\t ggmm: {},\t panoc: {}'.format(int(cont[3,0]), int(cont[3,1]), int(cont[3,2])) if use_panoc else 'min stepsize:\t pgm: {},\t ggmm: {}'.format(int(cont[3,0]), int(cont[3,1])))


def plot_fn(metric_name='movies'):
    M = pickle.load(open('store_movies.pkl', "rb"))
    import matplotlib.pyplot as plt

    linestyles = ['--', '-.', ':']
    markers = ['^', 'o',  's']

    fig1, ax1 = plt.subplots()
    markers_cycler = itertools.cycle(markers)
    linestyle_cycler = itertools.cycle(linestyles)
    MM = np.copy(M[7])
    M[7] = []
    for i in range(len(M[6])):
        M[7].append(MM[2*i])
    print(len(M[6]))
    print(len(M[7]))
    print(len(M[8]))
    ax1.plot(M[0],M[1],next(markers_cycler), markersize=8,
                    markevery=0.148, linestyle=next(linestyle_cycler), label='pgm')
    ax1.plot(M[3],M[4],next(markers_cycler), markersize=8,
                    markevery=0.133, linestyle=next(linestyle_cycler), label='ggmm')
    ax1.plot(M[6],M[7],next(markers_cycler), markersize=8,
                    markevery=0.15, linestyle=next(linestyle_cycler), label='p+') if len(M) > 6 else None
    #ax1.set_yscale('log')
    ax1.set_xlabel('time [s]')
    ax1.set_ylabel('function value')
    ax1.legend()
    ax1.grid()

    fig2, ax2 = plt.subplots()
    markers_cycler = itertools.cycle(markers)
    linestyle_cycler = itertools.cycle(linestyles)
    ax2.plot(M[0],M[2],next(markers_cycler), markersize=8,
                    markevery=0.15, linestyle=next(linestyle_cycler), label='pgm')
    ax2.plot(M[3],M[5],next(markers_cycler), markersize=8,
                    markevery=0.15, linestyle=next(linestyle_cycler), label='ggmm')
    ax2.plot(M[6],M[8],next(markers_cycler), markersize=8,
                    markevery=0.15, linestyle=next(linestyle_cycler), label='p+') if len(M) > 6 else None
    ax2.set_yscale('log')
    ax2.set_xlabel('time [s]')
    ax2.set_ylabel('stopping criterion')
    ax2.legend()
    ax2.grid()

    fig1.savefig('pp_{}_fval.pdf'.format(metric_name))
    fig2.savefig('pp_{}_criterion.pdf'.format(metric_name))


# main function

if problem == 'QP':
    test_QP()
elif problem == 'LR':
    test_LR()
elif problem == 'MC':
    test_MC()
elif problem == 'movies':
    test_movies()

if not problem == 'movies': 
    count_flag(problem)
    perf_prof_ccqp('runtime',problem)
    perf_prof_ccqp('f_val',problem)
    perf_prof_ccqp('iters',problem)
    perf_prof_ccqp('f_evals',problem)
else:
    plot_fn()

