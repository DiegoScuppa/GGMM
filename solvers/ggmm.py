"""
GGMM: projected spectral gradient method with momentum for  min f(x)  s.t.  x in D.

At every iteration

    z_k = x_k - alpha_k grad f(x_k) + beta_k s_k,   s_k = x_k - x_{k-1},   x_{k+1} = P_D(z_k),

where P_D is a (possibly multivalued) projection onto D.  The initial pair (alpha_k, beta_k) minimizes the 2D model
of solvers/model.py along span{grad f(x_k), s_k} (Dai-Kou estimate of the curvature, no memory of pairs), built in the
reduced space at x_k (support for the cardinality constraint, tangent space of the fixed-rank manifold for the rank,
tangent space of the face of x_k for the l1 sphere).  The pair is then reduced by a nonmonotone Armijo line search

    f(x_{k+1}) <= max_{j < M} f(x_{k-j}) - c / (2 alpha_k) ||x_{k+1} - x_k||^2,

backtracking  alpha <- delta alpha,  beta <- delta^a beta.

momentum=False gives the projected gradient method with the safeguarded Barzilai-Borwein stepsize (PGM).
kappa < 1 (cardinality only): when a trial point is rejected having changed the support, a second trial with a
diagonal metric (shorter stepsize off the support) is tested at the same (alpha, beta) before backtracking.
"""

from collections import deque
from time import perf_counter

import numpy as np
from scipy.linalg.blas import daxpy

from .base import SUPP_TOL, BaseSolver
from .model import alpha_box, dk_qp


def axpy(a, x, y):
    """y += a x in place without the temporary a x (BLAS daxpy on contiguous float64 arrays)."""
    if y.dtype == np.float64 and x.dtype == np.float64 and y.flags.c_contiguous and x.flags.c_contiguous:
        daxpy(x.ravel(), y.ravel(), a=a)      # ravel of a contiguous array is a view: y is updated
    else:
        y += a * x
    return y


class GGMM(BaseSolver):

    def __init__(self, problem, momentum=True, M=10, c=1e-5, a=1.001, delta=0.5, alpha_min=1e-6, alpha_max=1e6,
                 alpha_init=1.0, alpha_lim=1e-12, beta_max=1e6, kappa=1.0, dk_factor=1.1, **base_options):
        """
        momentum    : False -> PGM (beta = 0)
        M           : memory of the nonmonotone reference value (max of the last M values of f)
        c           : Armijo parameter
        delta       : backtracking factor of alpha;  a: beta is multiplied by delta^a
        alpha_min, alpha_max : safeguards of the BB stepsize (alpha_max is also used when s^T y <= 0)
        alpha_init  : stepsize of the first iteration
        alpha_lim   : the run stops (flag 3) when the line search fails with alpha smaller than this
        beta_max    : upper bound of beta
        kappa       : cardinality, in (0, 1].  kappa < 1: metric fallback trial, see run();  1: no fallback
        dk_factor   : factor lambda of the Dai-Kou estimate  g^T B g = lambda ||y||^2 / (s^T y) ||g||^2  of the 2D
                      model (3/2 in Dai, Kou 2016); lambda > 1 makes the 2D Hessian positive definite
        base_options: tol, tol_mode, timelimit, max_iters, store, verbose (see BaseSolver)
        """
        super().__init__(problem, **base_options)
        if not 0 < kappa <= 1:
            raise ValueError('kappa must be in (0, 1]')
        self.momentum = momentum
        self.M = M
        self.c = c
        self.a = a
        self.delta = delta
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.alpha_init = alpha_init
        self.alpha_lim = alpha_lim
        self.beta_max = beta_max
        self.kappa = kappa
        self.dk_factor = dk_factor

        # Reusable work array, factors of the last two iterates (rank constraint, see red) and the last step.
        self._buf = None
        self._fac = self._fac_prev = None
        self._step = None
        # Traces of the initial coefficients of the line search (store=True).
        self.alphas, self.betas = [], []

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self, x0):
        prob = self.problem
        ip = prob.inner_prod
        alpha_min, alpha_max, alpha_lim = self.alpha_min, self.alpha_max, self.alpha_lim
        a, c, delta = self.a, self.c, self.delta
        metric = self.type == 'cardinality' and self.kappa < 1

        x = np.copy(x0)
        g = self.eval_grad(x)
        f = self.eval_f(x)
        s = np.zeros_like(x)
        past = deque([f], maxlen=self.M)    # last M values of f
        mu = f                              # nonmonotone reference value max(past)
        time0 = perf_counter()

        while True:
            # ---- Initial pair (alpha, beta) of the line search.
            if self.iters == 0:
                alpha, beta = self.alpha_init, 0.0
            else:
                s = x - x_prev
                # y = g - g_prev only enters an inner product: reusable buffer (no new large array).
                y = np.subtract(g, g_prev, out=self.buffer(g))
                sy = ip(s, y)
                self._step = (s, x, x_prev)
                # Safeguarded BB stepsize, alpha_max if s^T y <= 0.
                if sy > 0:
                    alpha = max(alpha_min, min(prob.norm(s)**2 / sy, alpha_max))
                else:
                    alpha = alpha_max
                beta = 0.0
                if self.momentum:
                    alpha, beta = self.initial_coefficients(alpha, x, g, g_prev, s)

            if self.store:
                self.alphas.append(alpha)
                self.betas.append(beta)

            # ---- Metric fallback (kappa < 1, only when |supp(x)| = s): diagonal metric H = alpha diag(w), w = 1 on
            # the support of x and kappa off it, i.e. the trial  P^w_D(x + w (-alpha g + beta s)),  with P^w_D the
            # projection in the norm weighted by 1/w (problem.proj_D_metric).  Since H <= alpha I, the same Armijo
            # test is used.
            w = None
            if metric:
                supp = np.abs(x) > SUPP_TOL
                if np.count_nonzero(supp) == prob.s:
                    w = np.where(supp, 1.0, self.kappa)

            # ---- Nonmonotone line search.
            x_new = None
            while True:
                self.inner_iters += 1
                z = np.multiply(g, -alpha)       # z = x - alpha g + beta s with one new array
                z += x
                if beta:
                    axpy(beta, s, z)
                x_trial = prob.proj_D(z)
                f_trial = self.eval_f(x_trial)
                d = np.subtract(x_trial, x, out=self.buffer(x_trial))
                if f_trial <= mu - 0.5 * c / alpha * ip(d, d):
                    x_new, f_new = x_trial, f_trial
                    break

                if w is not None and np.any((np.abs(x_trial) > SUPP_TOL) != supp):
                    # The rejected trial changed the support: metric trial at the same (alpha, beta).
                    self.inner_iters += 1
                    x_m = prob.proj_D_metric(x + w * (-alpha * g + beta * s), w)
                    f_m = self.eval_f(x_m)
                    if f_m <= mu - 0.5 * c / alpha * ip(x_m - x, x_m - x):
                        x_new, f_new = x_m, f_m
                        break

                if alpha * delta < alpha_lim:
                    break
                alpha *= delta
                beta *= delta**a

            if x_new is None:
                self.message('Line search failed: stepsize alpha too small ({})'.format(alpha))
                self.flag = 3
                break

            # No copies: x, g, x_new are never modified in place (new arrays at every step).
            x_prev, g_prev = x, g
            x, f = x_new, f_new
            g = self.eval_grad(x)
            if self.type == 'matrix':
                # Factors of the last projection = factors of x (the accepted trial is the last projection), kept
                # for two iterates: the step s = x - x_prev in the reduced space from the factors (see red).
                if getattr(prob, 'last_proj', None) is x:
                    self._fac_prev, self._fac = self._fac, (x, prob.U, prob.S, prob.Vt)
                else:
                    self._fac = None

            self.iters += 1
            if self.termination(x, g, f, time0):
                self.flag = 0
                break
            if self.check_budget(time0):
                break

            past.append(f)
            mu = max(past)

        return x

    # ------------------------------------------------------------------
    # 2D model
    # ------------------------------------------------------------------

    def initial_coefficients(self, alpha0, x, g, g_prev, s):
        """
        Initial pair (alpha, beta) of the line search from the 2D model (solvers.model), every quantity being computed
        in the reduced space at x (see red):  g^T B s = g^T y,  s^T B s = s^T y  (secant equation B s = y) and the
        Dai-Kou estimate  g^T B g = dk_factor ||y||^2 / (s^T y) ||g||^2,  alpha in [alpha0/100, 10 alpha0].

        alpha0     : safeguarded BB stepsize (alpha_max if s^T y <= 0), centre of the box of alpha (alpha_box)
        g, g_prev  : grad f(x_k), grad f(x_{k-1});   s = x_k - x_{k-1}

        If s^T y <= 0 (reduced vectors) the secant information is not used: (alpha0, 0), i.e. the minimizer of the
        model with B = I/alpha0 (a gradient step with the long stepsize alpha0, alpha_max when also the full s^T y
        is <= 0).
        """
        ip = self.problem.inner_prod
        gg, gp, ss = self.red(x, g, g_prev, s)
        yy = gg - gp
        sy, ss2, g2 = ip(ss, yy), ip(ss, ss), ip(gg, gg)
        if sy <= 0 or ss2 == 0 or g2 == 0:
            return alpha0, 0.0
        alo, ahi = alpha_box(alpha0, self.alpha_min, self.alpha_max)
        return dk_qp(g2, ip(gg, ss), ip(gg, yy), sy, ip(yy, yy), self.dk_factor, alo, ahi, self.beta_max)

    # ------------------------------------------------------------------
    # Reduced space
    # ------------------------------------------------------------------

    def red(self, x, *vs):
        """
        Coordinates of each v in vs in the reduced space at x (an isometry, so inner products are preserved):
          'cardinality': v on the support of x, zero elsewhere (full length);
          'matrix'     : tangent space of the fixed-rank manifold at x = U S V^T,
                         P_T(v) = U M V^T + Up V^T + U Vp^T,  M = U^T v V,  Up = (I - UU^T) v V,
                         Vp = (I - VV^T) v^T U,  ||P_T(v)||^2 = ||M||^2 + ||Up||^2 + ||Vp||^2   (cost O(mnr));
          'l1_sphere'  : problem.tangent_coords (projection onto the tangent space of the face of x).
        """
        if self.type == 'cardinality':
            mask = np.abs(x) > SUPP_TOL
            return tuple(np.where(mask, v, 0.0) for v in vs)

        if self.type == 'l1_sphere':
            return tuple(self.problem.tangent_coords(x, v) for v in vs)

        # 'matrix': U, Vt are the factors of the last projection, i.e. of the current iterate.
        U = getattr(self.problem, 'U', None)
        Vt = getattr(self.problem, 'Vt', None)
        if U is None or Vt is None:
            return vs
        V = Vt.T
        cache = self.tangent_cache
        step_fac = self.step_factors(x, U, Vt)
        out = []
        for v in vs:
            if cache is not None and v is cache[0] and U is cache[1] and Vt is cache[2]:
                # U^T g and g V already computed by the stopping test at the same point.
                Utv, vV = cache[3], cache[4]
            elif step_fac is not None and v is step_fac[0]:
                # s = x - x_prev = U S V^T - U' S' V'^T  (both iterates are projections): with V^T V = I,
                #   s V = U S - U' S' (V'^T V),   U^T s = S V^T - (U^T U') S' V'^T,   O((m + n) r^2)
                # instead of two m x n by r products.
                _, S, Up_, Sp_, Vtp_ = step_fac
                vV = U * S - (Up_ * Sp_) @ (Vtp_ @ V)
                Utv = S[:, None] * Vt - ((U.T @ Up_) * Sp_) @ Vtp_
            else:
                vV = v @ V
                Utv = U.T @ v
            M = Utv @ V
            Up = vV - U @ M
            Vp = Utv.T - V @ M.T
            out.append(np.concatenate((M.ravel(), Up.ravel(), Vp.ravel())))
        return tuple(out)

    def step_factors(self, x, U, Vt):
        """
        Rank constraint: (s, S, U', S', V'^T) if the last step s = x - x_prev is the difference of two projections
        whose factors are known (U, Vt current factors of x;  U', S', V'^T of x_prev), None otherwise.
        """
        st, cur, prev = self._step, self._fac, self._fac_prev
        if st is None or cur is None or prev is None:
            return None
        s, xs, xps = st
        if not (xs is x and cur[0] is x and prev[0] is xps and cur[1] is U and cur[3] is Vt):
            return None
        S, Up_, Sp_, Vtp_ = cur[2], prev[1], prev[2], prev[3]
        if S is None or Up_ is None or Sp_ is None or Vtp_ is None or S.shape != (U.shape[1],) \
                or Sp_.shape != (Up_.shape[1],):
            return None
        return s, S, Up_, Sp_, Vtp_

    def buffer(self, like):
        """Reusable work array with the shape and dtype of `like` (contents are overwritten by the caller)."""
        b = self._buf
        if b is None or b.shape != like.shape or b.dtype != like.dtype:
            b = self._buf = np.empty_like(like)
        return b
