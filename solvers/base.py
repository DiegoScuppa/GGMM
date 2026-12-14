"""
Common part of the solvers: evaluation counters, stopping criterion, traces and the final summary.

Termination flags:  0 converged,  1 time limit,  2 maximum number of iterations,  3 stepsize too small.
"""

from time import perf_counter

import numpy as np

FLAGS = {0: 'converged', 1: 'max_time', 2: 'max_iter', 3: 'small_step'}

# Cardinality constraint: entries with |x_i| <= SUPP_TOL are outside the support.
SUPP_TOL = 1e-7


class BaseSolver:

    def __init__(self, problem, tol=1e-5, tol_mode='rel', timelimit=600, max_iters=10**9, store=False,
                 verbose=True):
        """
        problem   : instance of problems.Problem, with type 'cardinality', 'matrix' (rank) or 'l1_sphere'
        tol       : tolerance of the stopping criterion
        tol_mode  : 'rel' -> the stationarity measure is compared with tol * ||grad f(x0)||_inf, so the test is
                    invariant to the scaling of f (x0 is the same for every solver, hence so is the threshold;
                    the gradient computed here is a setup cost, not counted);  'abs' -> compared with tol
        timelimit : seconds;  max_iters: outer iterations
        store     : keep the traces tt (time), ff (f) and nn (stationarity measure) of the run
        verbose   : print the messages of the run and the final summary
        """
        self.problem = problem
        self.x = problem.get_x0()
        self.type = problem.type
        if self.type not in ('cardinality', 'matrix', 'l1_sphere'):
            raise ValueError('unknown problem type {}'.format(self.type))

        if tol_mode not in ('rel', 'abs'):
            raise ValueError('unknown tol_mode {}'.format(tol_mode))
        self.tol = tol
        self.tol_mode = tol_mode
        self.tol_ref = 1.0
        if tol_mode == 'rel':
            g0 = problem.grad_f(self.x)
            self.tol_ref = max(float(np.max(np.abs(g0))), np.finfo(float).tiny)
        self.tol_stop = tol * self.tol_ref

        self.timelimit = timelimit
        self.max_iters = max_iters
        self.store = store
        self.verbose = verbose

        # Counters: every evaluation of f and grad f done by the method (not the final one of solve(), used only
        # for the report).
        self.iters = 0
        self.inner_iters = 0
        self.f_evals = 0
        self.g_evals = 0
        self.flag = None

        # U^T g and g V computed by the rank stopping test, reused by the reduced space of GGMM (same point).
        self.tangent_cache = None

        # Traces (store=True).
        self.tt, self.ff, self.nn = [], [], []

    # ------------------------------------------------------------------

    def run(self, x0):
        """Runs the method from x0 and returns the final point.  Implemented by the subclasses."""
        raise NotImplementedError

    def solve(self):
        tic = perf_counter()
        self.x = self.run(self.x)
        t = perf_counter() - tic
        f = self.problem.f(self.x)
        if self.verbose:
            print('f = {}, flag = {}, time = {:.3f}, iters = {}, inner_iters = {}, f_evals = {}, g_evals = {}'.format(
                f, self.flag, t, self.iters, self.inner_iters, self.f_evals, self.g_evals))
        return {'f': f, 't': t, 'sol': self.x, 'iters': self.iters, 'inner_iters': self.inner_iters,
                'f_evals': self.f_evals, 'g_evals': self.g_evals, 'flag': self.flag}

    def message(self, text):
        if self.verbose:
            print(text)

    # ------------------------------------------------------------------

    def eval_f(self, x):
        self.f_evals += 1
        return self.problem.f(x)

    def eval_grad(self, x):
        self.g_evals += 1
        return self.problem.grad_f(x)

    def lipschitz_estimate(self, x, g):
        """
        Lower bound on the local Lipschitz constant of grad f at x, as `lower_bound_smoothness_constant` of the
        reference PANOC+ implementation:  Lf = ||grad f(x + 1) - grad f(x)|| / ||1||.  One gradient evaluation.
        """
        g_ = self.eval_grad(x + np.ones_like(x))
        Lf = self.problem.norm(g - g_) / np.sqrt(x.size)
        if not np.isfinite(Lf) or Lf <= 0:      # degenerate estimate (e.g. f linear)
            Lf = 1.0
        return Lf

    def check_budget(self, time0):
        """Sets the flag and returns True if the iteration or time budget is exhausted."""
        if self.iters >= self.max_iters:
            self.message('Maximum iterations reached')
            self.flag = 2
            return True
        if perf_counter() - time0 > self.timelimit:
            self.message('Time limit exceeded at iteration {}'.format(self.iters))
            self.flag = 1
            return True
        return False

    def termination(self, x, g, f, time0):
        """Stopping criterion at x (g = grad f(x), f = f(x)); also records the traces."""
        if self.type == 'cardinality':
            # Gradient on the support (on all the entries if ||x||_0 < s).
            support = np.flatnonzero(np.abs(x) > SUPP_TOL)
            if support.size < self.problem.s:
                measure = np.linalg.norm(g, ord=np.inf)
            else:
                measure = np.linalg.norm(g[support], ord=np.inf)

        elif self.type == 'matrix':
            # Gradient projected on the tangent space of the fixed-rank manifold at x = U diag(sigma) V^T:
            # P_T(g) = UU^T g + (g - UU^T g) VV^T.  If rank(x) < r (smallest singular value <= SUPP_TOL),
            # B-stationarity requires grad f(x) = 0 (as ||x||_0 < s for cardinality): the measure is then the whole
            # gradient.
            U, Vt = self.problem.U, self.problem.Vt
            sigma = getattr(self.problem, 'S', None)
            if sigma is None or sigma.shape != (U.shape[1],):
                sigma = np.einsum('ij,ij->j', U, x @ Vt.T)
            if sigma.size == 0 or np.min(np.abs(sigma)) <= SUPP_TOL:
                measure = np.linalg.norm(g, ord=np.inf)
            else:
                # P_T(g) = [U, Up] [U^T g; V^T] with Up = g V - U (U^T g V): two m x n by r products and one
                # m x 2r by 2r x n product, no m x n temporaries; ||.||_inf as max(max, -min).
                Utg = U.T @ g
                gV = g @ Vt.T
                Up = gV - U @ (Utg @ Vt.T)
                g_proj = np.hstack((U, Up)) @ np.vstack((Utg, Vt))
                measure = max(g_proj.max(), -g_proj.min())
                self.tangent_cache = (g, U, Vt, Utg, gV)

        else:
            # l1 sphere: problem-defined measure of B-stationarity (problems.L1SphereProblem.stationarity).
            measure = self.problem.stationarity(x, g)

        if self.store:
            self.nn.append(measure)
            self.ff.append(f)
            self.tt.append(perf_counter() - time0)
        return measure < self.tol_stop
