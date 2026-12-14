# Projection-based methods with momentum under nonconvex geometric constraints

Code of the numerical experiments of

> M. Lapucci, D. Scuppa, *Fully Convergent Projection-based Methods with Momentum under Nonconvex Geometric Constraints*, arXiv:2607.22510 [math.OC], 2026. <https://arxiv.org/abs/2607.22510>

The repository contains a Python implementation of **GGMM**, a projected spectral gradient method with momentum for
problems of the form

$$\min_x f(x) \quad \text{s.t.} \quad x \in D,$$

with $f$ smooth and $D$ a nonconvex set with an easy projection (sparsity, low rank, $\ell_1$ sphere). It also contains the solvers it is compared with and the benchmark used in the experiments.

## Solvers

The solvers to compare are listed in `config.SOLVERS`:

| Label | Method |
|---|---|
| `ggmm` | GGMM |
| `ggmm-k` | GGMM with the metric fallback step for the cardinality constraint (`kappa = 0.01`) |
| `pgm` | projected gradient method with Barzilai-Borwein stepsize and nonmonotone line search (GGMM without momentum) |
| `pgm-k` | `pgm` with the metric fallback step for the cardinality constraint (`kappa = 0.01`) |
| `p+` | PANOC+ (De Marchi, Themelis 2022) with L-BFGS directions, as in the reference implementation of ProximalAlgorithms.jl |
| `p+m` | PANOC+ with momentum directions (same 2D model as GGMM, with the residual in place of the gradient) |

On the problems without a cardinality constraint `pgm-k` and `ggmm-k` are the same as `pgm` and `ggmm`, so they are
run only on `QP` and `LR` (option `"benchmarks"` in `config.SOLVERS`, see `config.CARDINALITY_BENCHMARKS`).

### Momentum coefficients

At every iteration GGMM tries $z = x - \alpha g + \beta s$, with $g = \nabla f(x)$, $s = x - x_{\rm prev}$,
$y = g - g_{\rm prev}$, and $x_{\rm new} = P_D(z)$. The initial pair $(\alpha, \beta)$ of the line search minimizes the
quadratic model

$$q(\alpha, \beta) = -\alpha\, g^\top g + \beta\, g^\top s + \tfrac12 \left(\alpha^2\, g^\top B g - 2\alpha\beta\, g^\top B s + \beta^2\, s^\top B s\right)$$

on $[\alpha_0/100,\ 10\,\alpha_0] \times [0, \beta_{\max}]$, with $\alpha_0$ the safeguarded Barzilai-Borwein stepsize
$s^\top s / s^\top y$ ($\alpha_{\max}$ if $s^\top y \le 0$). Every vector is first restricted to the reduced space at $x$
(support, tangent space of the fixed-rank manifold, tangent space of the face of the $\ell_1$ sphere). No matrix
$B$ and no memory of pairs are used: $g^\top B s = g^\top y$ and $s^\top B s = s^\top y$ (secant equation), and
$g^\top B g$ is estimated as in Dai, Kou (2016):

$$g^\top B g = \lambda \frac{\Vert y\Vert^2}{s^\top y} \Vert g\Vert^2, \qquad \lambda = \texttt{dk\_factor} > 1,$$

which makes the model strictly convex. If $s^\top y \le 0$ the initial pair is $(\alpha_0, 0)$. PANOC+ with momentum uses the same model with the residual in place of the gradient,
and the forward-backward direction when $s^\top y \le 0$.

## Benchmarks

| Name | Problem | Constraint | Data |
|---|---|---|---|
| `QP` | sparse quadratic problems | $\Vert x\Vert_0 \le s$ | generated from a seed |
| `LR` | sparse logistic regression (24 LIBSVM datasets) | $\Vert w\Vert_0 \le s$ | `data/LR` |
| `MC` | synthetic 1-bit matrix completion | $\mathrm{rank}(X) \le r$ | generated from a seed |
| `movies` | 1-bit matrix completion on MovieLens | $\mathrm{rank}(X) \le r$ | `data/movies` |
| `SPR` | sparse phase retrieval | $\Vert x\Vert_1 = R$ | generated from a seed |

The parameters of the instances are in `config.py`. The synthetic instances are generated, deterministically, when
they are loaded.

## Installation

```bash
pip install -r requirements.txt
```

`scikit-learn` and `certifi` are only needed by `data_generation.py` (LIBSVM files, `rcv1`, downloads).

### Data

`data/LR/LR_<dataset>.pkl` (scaled LIBSVM datasets) and `data/movies/ratings.pkl` are included, except
`data/LR/LR_gisette.pkl`, which is larger than the GitHub file size limit. To rebuild it, run

```bash
python data_generation.py LR gisette
```

Without that file, the `LR` benchmark skips the `gisette` instances with a warning.

`data_generation.py` downloads the raw data from the original sources, builds the `.pkl` files and does not keep the
raw files:

* `LR`: training sets of the [LIBSVM binary datasets](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html)
  (file of each dataset in `data_generation.LR_FILES`). `rcv1` (`rcv1.binary`) is no longer downloadable there and is
  rebuilt, identical, from `sklearn.datasets.fetch_rcv1`;
* `movies`: `ratings.csv` of the [MovieLens](https://grouplens.org/datasets/movielens/) *ml-latest-small* dataset.

```bash
python data_generation.py LR                 # all the datasets of config.LR_DATASETS
python data_generation.py LR heart sonar     # some datasets
python data_generation.py movies
```

If a download fails, download the file manually and pass its folder with `--raw-dir DIR` (files named as on the
source, e.g. `german.numer`, `gisette_scale.bz2`, `ratings.csv`).

## Usage

```bash
python main.py                            # benchmark, solvers and parameters of config.py
python main.py --benchmark LR --jobs 8    # override BENCHMARK (QP, LR, MC, movies, SPR) and N_JOBS
python main.py --resume results/run_...   # complete an interrupted run
python report.py results/run_...          # redo stats, summary and profiles of a run
python report.py results/run_... --solvers pgm ggmm   # report on a subset of the solvers
```

Every (instance, solver) pair is a separate task, run in parallel on `N_JOBS` processes with `BLAS_THREADS`
BLAS threads each. The runs are deterministic: the counts (iterations, evaluations) and the final $f$ do not depend
on the number of processes. CPU times measured with many parallel processes are somewhat larger, so use few jobs for
the timings to report.

Every run creates `results/run_<date>_<time>_<benchmark>/` with

* `config.txt`: copy of `config.py`; `tasks.pkl`: the tasks of the run (used by `--resume`);
* `runs/<instance>/<solver>.pkl`: result of every run (and the traces, with `STORE_TRACES` or for `movies`);
* `log.txt`: one line per completed run;
* `stats.csv`: termination flag, final $f$, time, iterations, inner iterations, evaluations of $f$ and $\nabla f$;
* `summary.txt`: termination flags, shifted geometric means of the costs relative to the first solver, gaps of the
  final $f$ from the best one;
* `profiles/`: performance profiles (`PROFILE_METRICS`) and profile of the relative gap of $f$;
* `traces/`: $f$ and stationarity measure versus time (`movies`).

### Stopping rule

The stopping rule is the same for every solver: stationarity measure $\le$ `TOL` $\cdot \Vert\nabla f(x_0)\Vert_\infty$,
or `TIME_LIMIT` seconds, or `MAX_ITERS` iterations. The stationarity measure is

* cardinality: $\Vert\nabla f(x)\Vert_\infty$ restricted to the support of $x$ (all the entries if $\Vert x\Vert_0 < s$);
* rank: $\Vert\nabla f(x)\Vert_\infty$ projected on the tangent space of the fixed-rank manifold (the whole gradient if
  $\mathrm{rank}(X) < r$);
* $\ell_1$ sphere: problem-defined measure of B-stationarity (`problems.py`).

Termination flags: 0 converged, 1 time limit, 2 maximum number of iterations, 3 line search failure.

## Structure

| File | Content |
|---|---|
| `config.py` | benchmark, instances, solvers and their parameters, stopping rule, parallel jobs, output |
| `main.py` | runs every (instance, solver) pair in parallel and saves the outputs |
| `report.py` | `stats.csv`, `summary.txt`, performance profiles, traces (also on an existing run) |
| `runner.py` | one run in a worker process: builds the problem, runs the solver, saves the result |
| `benchmarks.py` | instances selected in `config.py` and their loading |
| `problems.py` | objective functions, projections and stationarity measures of the problems |
| `data_generation.py` | generation of the synthetic instances, download and preprocessing of the real data |
| `solvers/base.py` | evaluation counters, stopping criterion, traces |
| `solvers/ggmm.py` | GGMM and PGM |
| `solvers/panocplus.py` | PANOC+ (L-BFGS or momentum directions) |
| `solvers/model.py` | two-dimensional quadratic model (Dai-Kou estimate) used to compute the momentum coefficients |

## Citation

If you use this code, please cite

```bibtex
@misc{lapucci2026geometricgradientmethodsmomentum,
      title={Fully Convergent Projection-based Methods with Momentum under Nonconvex Geometric Constraints},
      author={Matteo Lapucci and Diego Scuppa},
      year={2026},
      eprint={2607.22510},
      archivePrefix={arXiv},
      primaryClass={math.OC},
      url={https://arxiv.org/abs/2607.22510},
}
```
