"""
Outputs of a run (called at the end of main.py, or on an existing run):

    python report.py results/run_<date>_<time>_<benchmark>
    python report.py results/run_<date>_<time>_<benchmark> --solvers pgm ggmm     (only some solvers, outputs
                                                                                 in <run>/report_pgm_ggmm)

    stats.csv     one row per (instance, solver)
    summary.txt   termination flags, mean ratios of the costs with respect to the first solver, gaps in f
    profiles/     performance profiles (config.PROFILE_METRICS) and profile of the relative gap of f
    traces/       f and stationarity measure versus time, for the runs with stored traces (e.g. "movies")
"""

import csv
import glob
import itertools
import os
import pickle
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402
import matplotlib.ticker as ticker       # noqa: E402
import numpy as np                       # noqa: E402

import config                            # noqa: E402

STATS_FIELDS = ('instance', 'solver', 'method', 'n', 's', 'flag', 'status', 'f', 'time', 'iters', 'inner_iters',
                'f_evals', 'g_evals', 'load_time', 'error')
LINESTYLES = ['--', '-.', ':', '-']
MARKERS = ['^', 'o', 's', '+', 'x', 'd', 'v', '<', '>']
# Shifts of the shifted geometric means in summary.txt
SHIFT = {'time': 0.1, 'iters': 10, 'inner_iters': 10, 'f_evals': 10, 'g_evals': 10, 'evals': 10}


def load_run(run_dir):
    """Returns the solver labels (in the order of config.SOLVERS of the run), the instance names (in the order
    of the run) and the results {(instance, solver): result}."""
    with open(os.path.join(run_dir, 'tasks.pkl'), 'rb') as fh:
        tasks = pickle.load(fh)
    labels = list(dict.fromkeys(t['label'] for t in tasks))
    instances = list(dict.fromkeys(t['instance']['name'] for t in tasks))
    results = {}
    for path in glob.glob(os.path.join(run_dir, 'runs', '*', '*.pkl')):
        with open(path, 'rb') as fh:
            r = pickle.load(fh)
        r['evals'] = r['f_evals'] + r['g_evals']
        results[(r['instance'], r['solver'])] = r
    return labels, instances, results


def metric_value(r, metric):
    """Final f of every run with a finite value ('f_val'), or the cost of a converged run (inf otherwise)."""
    if metric == 'f_val':
        return r['f'] if np.isfinite(r['f']) else np.inf
    return r[metric] if r['flag'] == 0 else np.inf


# ----------------------------------------------------------------------

def save_stats(labels, instances, results, path):
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(STATS_FIELDS)
        for inst in instances:
            for lab in labels:
                r = results.get((inst, lab))
                if r is not None:
                    w.writerow([r.get(k) for k in STATS_FIELDS])


def summary(labels, instances, results):
    lines = []
    complete = [i for i in instances if all((i, lab) in results for lab in labels)]
    lines.append('Instances: {} ({} with all the solvers)'.format(len(instances), len(complete)))
    lines.append('')

    # Termination flags.
    statuses = ['converged', 'max_time', 'max_iter', 'small_step', 'error']
    w = max(12, max(len(lab) for lab in labels) + 2)
    lines.append('Termination'.ljust(w) + ''.join(s.rjust(12) for s in statuses))
    for lab in labels:
        cnt = [sum(results[(i, lab)]['status'] == s for i in complete) for s in statuses]
        lines.append(lab.ljust(w) + ''.join(str(c).rjust(12) for c in cnt))
    lines.append('')

    if not complete:
        return '\n'.join(lines)

    # Shifted geometric means, with the failures counted as 2 x the largest value on the instance.
    ref = labels[0]
    metrics = ['time', 'iters', 'inner_iters', 'f_evals', 'g_evals', 'evals']
    lines.append('Shifted geometric means relative to {} (failures = 2 x max on the instance; shifts {})'.format(
        ref, SHIFT))
    lines.append('solver'.ljust(w) + ''.join(m.rjust(13) for m in metrics))
    means = {}
    for m in metrics:
        vals = np.array([[results[(i, lab)][m] for lab in labels] for i in complete], dtype=float)
        ok = np.array([[results[(i, lab)]['flag'] == 0 for lab in labels] for i in complete])
        worst = np.nanmax(np.where(np.isfinite(vals), vals, np.nan), axis=1, keepdims=True)
        vals = np.where(ok, vals, 2 * np.nan_to_num(worst, nan=1.0))
        means[m] = np.exp(np.mean(np.log(vals + SHIFT[m]), axis=0)) - SHIFT[m]
    for j, lab in enumerate(labels):
        lines.append(lab.ljust(w) + ''.join('{:13.3f}'.format(means[m][j] / means[m][0]) for m in metrics))
    lines.append('')

    # Quality of the final f: gap from the best f found on the instance, better / worse than the first solver.
    lines.append('Final f: mean and max relative gap (f - f_best) / max(|f_best|, 1e-12), '
                 'instances with f better / worse than {} (relative tolerance 1e-6)'.format(ref))
    lines.append('solver'.ljust(w) + 'mean gap'.rjust(12) + 'max gap'.rjust(12) + 'better'.rjust(9)
                 + 'worse'.rjust(9))
    F = np.array([[results[(i, lab)]['f'] for lab in labels] for i in complete], dtype=float)
    F = np.where(np.isfinite(F), F, np.inf)
    fbest = np.min(F, axis=1, keepdims=True)
    gap = (F - fbest) / np.maximum(np.abs(fbest), 1e-12)
    tol = 1e-6 * np.maximum(np.abs(F[:, :1]), 1e-12)
    for j, lab in enumerate(labels):
        g = gap[:, j][np.isfinite(gap[:, j])]
        better = int(np.sum(F[:, j] < F[:, 0] - tol[:, 0]))
        worse = int(np.sum(F[:, j] > F[:, 0] + tol[:, 0]))
        lines.append(lab.ljust(w) + '{:11.2%} {:11.2%}'.format(np.mean(g) if g.size else np.nan,
                                                               np.max(g) if g.size else np.nan)
                     + str(better).rjust(9) + str(worse).rjust(9))
    return '\n'.join(lines)


# ----------------------------------------------------------------------
# Profiles
# ----------------------------------------------------------------------

def _new_axes(xlabel, ylabel):
    fig, ax = plt.subplots(1, 1)
    ax.set_xscale('log')
    ax.set_ylim([-0.05, 1.05])
    ax.set_xlabel(xlabel, fontsize=13)
    ax.set_ylabel(ylabel, fontsize=13)
    # plain tick labels: integers without decimals, small values with their own digits (0.001, 0.01, ...)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: '{:g}'.format(x)))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    return fig, ax


def _plot_curves(ax, taus, curves, labels):
    markers, styles = itertools.cycle(MARKERS), itertools.cycle(LINESTYLES)
    for curve, lab in zip(curves, labels):
        ax.plot(taus, curve, next(markers), markersize=8, markevery=0.15, linestyle=next(styles), label=lab)
    ax.legend(loc=4)


def performance_profile(scores, labels, metric, path, max_tau=100, step=0.01):
    """
    scores[i][j] = cost of solver i on problem j (inf = failure).  rho_i(tau) = fraction of the problems
    with cost <= tau * (best cost on the problem); problems where every solver fails count in the denominator.
    Returns the fraction of wins (tau = 1) of every solver.
    """
    S = np.array(scores, dtype=float)
    taus = np.arange(1.0, max_tau, step)
    solved = np.any(np.isfinite(S), axis=0)
    best = np.where(solved, np.min(S, axis=0), 1.0)
    ratios = np.where(solved, S / np.where(best > 0, best, 1.0), np.inf)
    curves = [(ratios[i][None, :] <= taus[:, None]).sum(axis=1) / S.shape[1] for i in range(S.shape[0])]

    fig, ax = _new_axes('performance ratio - {}'.format(metric), 'fraction of problems')
    ax.set_xlim([1, max_tau])
    ax.set_xticks([t for t in (1, 2, 4, 8, 16, 32, 64) if t <= max_tau])
    _plot_curves(ax, taus, curves, labels)
    fig.savefig(path)
    plt.close(fig)
    return [c[0] for c in curves]


def fval_profile(scores, labels, path, max_tau=100, step=0.001):
    """Fraction of the problems with relative gap |f - f_best| / |f_best| <= tau."""
    S = np.array(scores, dtype=float)
    taus = np.arange(0.0, max_tau, step)
    solved = np.any(np.isfinite(S), axis=0)
    best = np.where(solved, np.min(S, axis=0), 1.0)
    gaps = np.where(solved, np.abs(S - best) / np.maximum(np.abs(best), 1e-300), np.inf)
    curves = [(gaps[i][None, :] <= taus[:, None]).sum(axis=1) / S.shape[1] for i in range(S.shape[0])]

    fig, ax = _new_axes('t', 'p(rel_gap) < t')
    ax.set_xlim([step, max_tau])
    ax.set_xticks([t for t in (0.001, 0.01, 0.1, 1, 10, 100) if t <= max_tau])
    _plot_curves(ax, taus, curves, labels)
    fig.savefig(path)
    plt.close(fig)
    return [c[0] for c in curves]


def make_profiles(labels, instances, results, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    complete = [i for i in instances if all((i, lab) in results for lab in labels)]
    lines = []
    for metric in config.PROFILE_METRICS:
        scores = [[metric_value(results[(i, lab)], metric) for i in complete] for lab in labels]
        path = os.path.join(out_dir, 'pp_{}.{}'.format(metric, config.PLOT_FORMAT))
        if metric == 'f_val':
            wins = fval_profile(scores, labels, path, max_tau=config.FVAL_MAX_TAU)
        else:
            wins = performance_profile(scores, labels, metric, path, max_tau=config.PROFILE_MAX_TAU)
        lines.append('{:<12}'.format(metric) + '  '.join('{} {:.2f}'.format(lab, w) for lab, w in zip(labels, wins)))
    return '\n'.join(lines)


def time_markevery(t, n_markers=10, shift=0.0):
    """
    Indices of the points closest to n_markers equispaced times (shifted by the fraction `shift` of the spacing, so
    that the markers of different solvers do not overlap).  markevery=float spaces the markers along the length of
    the drawn line, which for oscillating traces with many iterations puts markers almost everywhere.
    """
    t = np.asarray(t, dtype=float)
    if t.size == 0:
        return []
    times = t[0] + (np.arange(n_markers) + shift) * (t[-1] - t[0]) / n_markers
    return sorted(set(np.minimum(np.searchsorted(t, times), t.size - 1).tolist()))


def plot_traces(labels, instances, results, out_dir):
    """f and stationarity measure versus time, one pair of figures per instance with stored traces."""
    for inst in instances:
        runs = [(lab, results[(inst, lab)]['traces']) for lab in labels
                if (inst, lab) in results and results[(inst, lab)].get('traces')]
        if not runs:
            continue
        os.makedirs(out_dir, exist_ok=True)
        # best f value found over all solvers on this instance
        f_best = min(np.min(np.asarray(tr['f'], dtype=float)) for _, tr in runs)
        for key, ylabel in (('f', r'$f - f_{best}$'), ('crit', 'stopping criterion')):
            fig, ax = plt.subplots()
            markers, styles = itertools.cycle(MARKERS), itertools.cycle(LINESTYLES)
            for j, (lab, tr) in enumerate(runs):
                t = np.asarray(tr['time'], dtype=float)
                y = np.asarray(tr[key], dtype=float)
                if key == 'f':
                    y = y - f_best
                    y[y <= 0] = np.nan   # zero gap cannot be drawn in log scale
                every = max(1, getattr(config, 'TRACE_EVERY', 1))
                if key == 'crit':
                    # mean over consecutive blocks of TRACE_EVERY iterations (the last block may be shorter),
                    # drawn at the mean time of the block: smooths the oscillations.  The first and last values
                    # are drawn as they are.
                    starts = np.arange(0, t.size, every)
                    counts = np.minimum(starts + every, t.size) - starts
                    y_mean = np.add.reduceat(y, starts) / counts
                    t_mean = np.add.reduceat(t, starts) / counts
                    t = np.concatenate(([t[0]], t_mean, [t[-1]]))
                    y = np.concatenate(([y[0]], y_mean, [y[-1]]))
                else:
                    # one point every TRACE_EVERY iterations, and the last one
                    idx = np.unique(np.append(np.arange(0, t.size, every), t.size - 1))
                    t, y = t[idx], y[idx]
                ax.plot(t, y, next(markers), markersize=8, linewidth=1,
                        markevery=time_markevery(t, shift=(j + 0.5) / len(runs)),
                        linestyle=next(styles), label=lab)
            ax.set_yscale('log')
            ax.set_xlabel('time [s]')
            ax.set_ylabel(ylabel)
            ax.legend()
            ax.grid()
            fig.savefig(os.path.join(out_dir, '{}_{}.{}'.format(inst, key, config.PLOT_FORMAT)))
            plt.close(fig)


# ----------------------------------------------------------------------

def make_report(run_dir, solvers=None):
    """Writes stats, summary, profiles and traces of a run.  With solvers (list of labels) only those solvers are
    reported, in the given order (the first one is the reference of the summary), and the outputs go to
    run_dir/report_<label1>_<label2>_... so that the full report of the run is not overwritten."""
    labels, instances, results = load_run(run_dir)
    out_dir = run_dir
    if solvers:
        unknown = [s for s in solvers if s not in labels]
        if unknown:
            sys.exit('Unknown solvers {}; available: {}'.format(unknown, labels))
        labels = list(dict.fromkeys(solvers))
        results = {k: r for k, r in results.items() if k[1] in labels}
        out_dir = os.path.join(run_dir, 'report_' + '_'.join(labels))
        os.makedirs(out_dir, exist_ok=True)
    if not results:
        print('No results in {}'.format(run_dir))
        return
    save_stats(labels, instances, results, os.path.join(out_dir, 'stats.csv'))
    text = summary(labels, instances, results)
    if len(instances) > 1:
        text += '\n\nFraction of wins (tau = 1 in the profiles)\n'
        text += make_profiles(labels, instances, results, os.path.join(out_dir, 'profiles'))
    plot_traces(labels, instances, results, os.path.join(out_dir, 'traces'))
    with open(os.path.join(out_dir, 'summary.txt'), 'w', encoding='utf-8') as fh:
        fh.write(text + '\n')
    print('\n' + text)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Report of a run.')
    parser.add_argument('run_dir', help='results/run_<date>_<time>_<benchmark>')
    parser.add_argument('--solvers', nargs='+', metavar='LABEL',
                        help='report only these solvers (labels of config.SOLVERS of the run); default: all')
    args = parser.parse_args()
    make_report(args.run_dir, args.solvers)
