"""
Runs the solvers of config.SOLVERS on the instances of the chosen benchmark, in parallel on N_JOBS processes
(one task = one (instance, solver) pair), and saves every output in

    results/run_<date>_<time>_<benchmark>/
        config.txt      copy of config.py
        tasks.pkl       list of the tasks of the run (used by --resume)
        runs/<instance>/<solver>.pkl   result of every run (statistics, and traces if stored)
        stats.csv       final statistics of every (instance, solver) pair
        summary.txt     termination flags and mean ratios with respect to the first solver
        profiles/       performance profiles and f_val profile (or traces/ for "movies")
        log.txt         one line per completed run

Usage:
    python main.py                          benchmark, solvers and parameters of config.py
    python main.py --benchmark LR --jobs 8  override BENCHMARK and N_JOBS
    python main.py --resume results/run_... runs only the tasks of that run without a result file
    python report.py results/run_...        redoes stats, summary and profiles of a run
"""

import argparse
import os
import pickle
import shutil
import sys
from datetime import datetime
from time import perf_counter

import config

# BLAS/OpenMP threads of each process: set before numpy is imported (also here, in the main process), and
# inherited by the worker processes.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = str(config.BLAS_THREADS)

from concurrent.futures import ProcessPoolExecutor, as_completed   # noqa: E402

import report                                                     # noqa: E402
from benchmarks import BENCHMARKS, build_instances                # noqa: E402
from runner import result_path, run_task                          # noqa: E402

DEFAULTS = {'ggmm': config.GGMM, 'panoc': config.PANOC}


def solver_options(spec, benchmark):
    """Options of a solver: defaults of its method, then the options of config.SOLVERS, then the stopping rule."""
    spec = dict(spec)
    method = spec.pop('method')
    spec.pop('benchmarks', None)
    options = {**DEFAULTS[method], **spec}
    options.update(method=method, tol=config.TOL[benchmark], tol_mode=config.TOL_MODE,
                   timelimit=config.TIME_LIMIT[benchmark], max_iters=config.MAX_ITERS,
                   store=config.STORE_TRACES or benchmark == 'movies')
    return options


def active_solvers(benchmark):
    """Solvers of config.SOLVERS run on this benchmark (option "benchmarks": only on those)."""
    return {label: spec for label, spec in config.SOLVERS.items()
            if benchmark in spec.get('benchmarks', BENCHMARKS)}


def build_tasks(benchmark, run_dir):
    instances = build_instances(config, benchmark)
    tasks = []
    for inst in instances:
        for label, spec in active_solvers(benchmark).items():
            tasks.append({'instance': inst, 'label': label, 'options': solver_options(spec, benchmark),
                          'run_dir': run_dir, 'save_solution': config.SAVE_SOLUTIONS})
    return tasks


def format_result(res):
    if res['error']:
        return '{:<32} {:<12} error: {}'.format(res['instance'], res['solver'], res['error'])
    return '{:<32} {:<12} {:<10} f = {: .10e}  it = {:<7} f_ev = {:<7} g_ev = {:<7} time = {:.2f} s'.format(
        res['instance'], res['solver'], res['status'], res['f'], res['iters'], res['f_evals'], res['g_evals'],
        res['time'])


def run_all(tasks, n_jobs, log_path):
    n = len(tasks)
    if n == 0:
        print('Nothing to run.')
        return
    # Most expensive instances first, to balance the load at the end of the run.
    tasks = sorted(tasks, key=lambda t: -t['instance']['size'])
    tic = perf_counter()
    with open(log_path, 'a', encoding='utf-8') as log:
        def done(k, res):
            line = '[{:>{w}}/{}] {}'.format(k, n, format_result(res), w=len(str(n)))
            print(line, flush=True)
            log.write(line + '\n')
            log.flush()

        if n_jobs <= 1:
            for k, task in enumerate(tasks, 1):
                done(k, run_task(task))
        else:
            with ProcessPoolExecutor(max_workers=n_jobs) as pool:
                futures = [pool.submit(run_task, t) for t in tasks]
                try:
                    for k, fut in enumerate(as_completed(futures), 1):
                        done(k, fut.result())
                except KeyboardInterrupt:
                    print('\nInterrupted: cancelling the pending runs (resume with --resume).')
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
    print('{} runs in {:.1f} s with {} process(es)'.format(n, perf_counter() - tic, n_jobs))


def main():
    parser = argparse.ArgumentParser(description='GGMM benchmark (settings in config.py).')
    parser.add_argument('--benchmark', choices=BENCHMARKS, help='override config.BENCHMARK')
    parser.add_argument('--jobs', type=int, help='override config.N_JOBS')
    parser.add_argument('--resume', metavar='RUN_DIR', help='complete an interrupted run')
    args = parser.parse_args()
    n_jobs = args.jobs if args.jobs is not None else config.N_JOBS

    if args.resume:
        run_dir = os.path.abspath(args.resume)
        with open(os.path.join(run_dir, 'tasks.pkl'), 'rb') as fh:
            all_tasks = pickle.load(fh)
        for t in all_tasks:
            t['run_dir'] = run_dir
        tasks = [t for t in all_tasks
                 if not os.path.exists(result_path(run_dir, t['instance']['name'], t['label']))]
        print('Resuming {}: {} of {} runs left'.format(run_dir, len(tasks), len(all_tasks)))
    else:
        benchmark = args.benchmark or config.BENCHMARK
        stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        run_dir = os.path.join(config.ROOT, 'results', 'run_{}_{}'.format(stamp, benchmark))
        os.makedirs(run_dir)
        shutil.copy(os.path.join(config.ROOT, 'config.py'), os.path.join(run_dir, 'config.txt'))
        tasks = build_tasks(benchmark, run_dir)
        with open(os.path.join(run_dir, 'tasks.pkl'), 'wb') as fh:
            pickle.dump(tasks, fh, pickle.HIGHEST_PROTOCOL)
        n_solvers = len(active_solvers(benchmark))
        print('{}: {} instances x {} solvers = {} runs on {} process(es)'.format(
            benchmark, len(tasks) // max(1, n_solvers), n_solvers, len(tasks), n_jobs))

    run_all(tasks, n_jobs, os.path.join(run_dir, 'log.txt'))
    report.make_report(run_dir)
    print('\nResults saved in {}'.format(run_dir))


if __name__ == '__main__':
    sys.exit(main())
