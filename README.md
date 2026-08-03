# Geometric Gradient Method with Momentum (GGMM)

This repository contains the implementation of the globally convergent projected gradient method with momentum described in:

[M. Lapucci and D. Scuppa, Fully Convergent Projection-based Methods with Momentum under Nonconvex Geometric Constraints, arXiv:2607.22510](https://arxiv.org/abs/2607.22510)

The code is organized as a small benchmark runner around the solver implementations, problem definitions, and plotting utilities.

## Requirements

The code targets Python 3.9 or newer and depends on:

- `numpy`
- `scipy`
- `scikit-learn`
- `matplotlib`

The standard library modules used in the project (`itertools`, `os`, `pickle`, `time`) are included with Python and do not need to be installed separately.

## Repository Structure

The main files are:

- `Solvers.py`: implementation of GGMM, the momentum-free projected gradient method (`momentum=False`), and the PANOC+ variant (`panoc=True`).
- `Problems.py`: problem classes for cardinality-constrained quadratic and logistic regression problems, and low-rank matrix completion.
- `utils.py`: helper functions for dataset loading, synthetic benchmark generation, and performance-profile plotting.
- `main.py`: script that runs the benchmark suite.

## Quick Start

1. Install the Python dependencies listed below.
2. Place the benchmark files in the expected folders under the repository root.
3. Open `main.py`, choose the experiment type, and set whether PANOC+ should be included.
4. Run:

```bash
python main.py
```

`main.py` currently supports four experiment settings:

- `QP`: quadratic problems with cardinality constraints
- `LR`: logistic regression with cardinality constraints
- `MC`: low-rank matrix completion problems
- `movies`: matrix completion on the MovieLens ratings benchmark

## Data Layout

The code expects benchmark files in the following folders:

- `problems_QP/`
- `problems_LR/`
- `problems_MC/`
- `problems_movies/`

The helper functions in `utils.py` can generate the corresponding `.pkl` files from the raw sources.

For data preparation, `utils.py` also reads raw inputs from:

- `problems_LR_txt/`
- `problems_movies_csv/`

The benchmark datasets are available in the Google Drive folder linked below. The `problems_*` subfolders contain the `.pkl` files used by the experiments, while `problems_LR_txt` and `problems_movies_csv` contain the raw files used to generate them:

https://drive.google.com/drive/u/1/folders/1-Ecjc__PD8Omrv4afwRRASy7AAiri-02

## Running the Experiments

After placing the benchmark files in the expected folders and selecting an experiment in `main.py`, run `python main.py`.

The script writes result files such as `results_QP.pkl`, `results_LR.pkl`, `results_MC.pkl`, `results_movies.pkl`, `store_movies.pkl`, and the performance-profile PDFs in the repository root.

The `RESULTS` folder contains the `results_*.pkl` files for the four benchmark settings, together with `store_movies.pkl`. These files can be used directly to reproduce the paper figures.

If you run the MovieLens experiment, `main.py` also stores time traces that can be plotted directly with the helper functions in `utils.py`.

## Citation

If you use this code in research, please cite:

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