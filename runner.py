"""
One run = one (instance, solver) pair, executed in a worker process by main.py.

run_task(task) builds the problem, runs the solver and saves  <run_dir>/runs/<instance>/<solver>.pkl  with the
statistics of the run (and the traces when store=True).  It returns the statistics without the traces, so only
small objects travel between the processes.  An error in a run does not stop the benchmark: the run is saved
with status 'error'.
"""

import os
import pickle
import traceback
from time import perf_counter

from benchmarks import load_problem
from solvers import FLAGS, make_solver


def result_path(run_dir, instance_name, label):
    return os.path.join(run_dir, 'runs', instance_name, label + '.pkl')


def run_task(task):
    instance, label, options = task['instance'], task['label'], dict(task['options'])
    method = options.pop('method')
    res = {'instance': instance['name'], 'benchmark': instance['benchmark'], 'solver': label, 'method': method,
           'options': options, 'n': None, 's': instance.get('s'), 'flag': None, 'status': 'error', 'f': float('nan'),
           'time': float('nan'), 'iters': 0, 'inner_iters': 0, 'f_evals': 0, 'g_evals': 0, 'load_time': 0.0,
           'error': None, 'pid': os.getpid()}
    traces = None
    try:
        tic = perf_counter()
        problem = load_problem(instance)
        res['load_time'] = perf_counter() - tic
        res['n'] = int(problem.x0.size)
        res['s'] = problem.s
        solver = make_solver(problem, method, verbose=task.get('verbose', False), **options)
        out = solver.solve()
        res.update(flag=out['flag'], status=FLAGS.get(out['flag'], 'error'), f=float(out['f']), time=out['t'],
                   iters=out['iters'], inner_iters=out['inner_iters'], f_evals=out['f_evals'],
                   g_evals=out['g_evals'])
        if solver.store:
            traces = {'time': solver.tt, 'f': solver.ff, 'crit': solver.nn}
            if hasattr(solver, 'alphas'):
                traces.update(alpha=solver.alphas, beta=solver.betas)
        if task.get('save_solution'):
            res['sol'] = out['sol']
    except Exception as e:
        where = traceback.extract_tb(e.__traceback__)[-1]
        res['error'] = '{}: {} ({}:{})'.format(type(e).__name__, e, os.path.basename(where.filename), where.lineno)

    path = result_path(task['run_dir'], instance['name'], label)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as fh:
        pickle.dump({**res, 'traces': traces}, fh, pickle.HIGHEST_PROTOCOL)
    res.pop('sol', None)
    return res
