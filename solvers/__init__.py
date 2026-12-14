"""
Solvers for  min f(x)  s.t.  x in D:

    GGMM       projected spectral gradient method with momentum (momentum=False: PGM)   solvers/ggmm.py
    PanocPlus  PANOC+ with L-BFGS directions (momentum=False) or momentum               solvers/panocplus.py

solvers/model.py contains the 2D quadratic model shared by the momentum variants, solvers/base.py the counters and
the stopping criterion.  make_solver(problem, method, **options) builds a solver from the options of config.SOLVERS.
"""

from .base import FLAGS, BaseSolver
from .ggmm import GGMM
from .panocplus import PanocPlus

METHODS = {'ggmm': GGMM, 'panoc': PanocPlus}


def make_solver(problem, method='ggmm', **options):
    if method not in METHODS:
        raise ValueError('unknown method {} (use one of {})'.format(method, list(METHODS)))
    return METHODS[method](problem, **options)
