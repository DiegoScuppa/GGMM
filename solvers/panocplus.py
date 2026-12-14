"""
PANOC+ (De Marchi, Themelis, "Proximal gradient algorithms under local Lipschitz gradient continuity", JOTA 2022),
translation of the reference Julia implementation (ProximalAlgorithms.jl, PANOCplus) for  min f(x)  s.t.  x in D
(nonsmooth term = indicator of D):

    z_k = P_D(x_k - gamma grad f(x_k)),   residual r_k = x_k - z_k,
    x_{k+1} = (1 - tau) z_k + tau (x_k + d_k),

with tau halved until the forward-backward envelope decreases enough (monotone test) and gamma halved when the local
upper model of f is violated.  Direction d_k:
    momentum=False : L-BFGS direction on the residual (the reference method);
    momentum=True  : d_k = -a_k r_k + b_k s_k, with (a_k, b_k) minimizing the 2D model of solvers/model.py with the
                     residual in place of the gradient and y = r_k - r_{k-1} (Dai-Kou estimate of r^T B r, no memory),
                     a in [a0/100, 10 a0], a0 = s^T s / s^T y.
The globalization (tau -> 0 gives the forward-backward step) does not depend on the direction.
"""

from time import perf_counter

import numpy as np

from .base import BaseSolver
from .model import alpha_box, dk_qp


class PanocPlus(BaseSolver):

    def __init__(self, problem, momentum=False, lbfgs_memory=5, beta_max=1e6, alpha_min=1e-6, alpha_max=1e6,
                 dk_factor=1.1, **base_options):
        """
        momentum      : False -> L-BFGS directions (reference PANOC+);  True -> momentum direction from the 2D model
        lbfgs_memory  : momentum=False, number of L-BFGS pairs (5 as in the reference implementation, LBFGS(5))
        beta_max      : momentum=True, upper bound of the momentum coefficient b
        alpha_min, alpha_max : momentum=True, safeguards of a0 = s^T s / s^T y and of the box of a
        dk_factor     : momentum=True, factor lambda of the Dai-Kou estimate  r^T B r = lambda ||y||^2 / (s^T y) ||r||^2
                        (3/2 in Dai, Kou 2016)
        base_options  : tol, tol_mode, timelimit, max_iters, store, verbose (see BaseSolver)
        """
        super().__init__(problem, **base_options)
        self.momentum = momentum
        self.lbfgs_memory = max(1, int(lbfgs_memory))
        self.beta_max = beta_max
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.dk_factor = dk_factor

    def run(self, x0):
        # Parameters of the reference implementation.
        alpha = 0.95
        beta = 0.5
        minimum_gamma = 1e-7
        max_backtracks = 20
        memory = self.lbfgs_memory
        momentum = self.momentum
        prob = self.problem
        ip = prob.inner_prod
        a_k, b_k = 1.0, 0.0
        time0 = perf_counter()

        x = np.copy(x0)
        z = np.copy(x)

        # gamma = alpha / Lf, with Lf a lower bound of the local Lipschitz constant at x0.
        g = self.eval_grad(x)
        Lf = self.lipschitz_estimate(x, g)
        gamma = alpha / Lf

        s_hist, y_hist, rho_hist = [], [], []

        def lbfgs_direction(residual):
            # Two-loop recursion, H0 = (s^T y / y^T y) I with the last pair.
            if not s_hist:
                return -residual
            q = np.copy(residual)
            alphas = []
            for s_, y_, rho in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
                a_ = rho * ip(s_, q)
                alphas.append(a_)
                q = q - a_ * y_
            yy = ip(y_hist[-1], y_hist[-1])
            scale = ip(s_hist[-1], y_hist[-1]) / yy if yy > 0 else 1.0
            r = scale * q
            for s_, y_, rho, a_ in zip(s_hist, y_hist, rho_hist, reversed(alphas)):
                b_ = rho * ip(y_, r)
                r = r + s_ * (a_ - b_)
            return -r

        while True:
            if self.iters == 0:
                # First iteration: only the backtracking of gamma at x0 (g = grad f(x0) already computed).
                x_trial = x
                fx_trial = self.eval_f(x_trial)
                g_trial = g
            else:
                if self.iters == 1:
                    d = -res
                elif momentum:
                    d = -a_k * res + b_k * s
                else:
                    d = lbfgs_direction(res)
                if not np.all(np.isfinite(d)):
                    d = -res
                tau = 1.0
                tau_backtracks = 0
                # Monotone sufficient decrease of the FBE, as in the reference implementation.
                sigma = beta * (0.5 / gamma) * (1 - alpha)
                tol_threshold = 10 * np.finfo(float).eps * (1 + abs(fbe))
                threshold = fbe - sigma * ip(res, res) + tol_threshold

            while True:
                self.inner_iters += 1
                if self.iters > 0:
                    x_trial = (1 - tau) * z + tau * (x + d)
                    fx_trial = self.eval_f(x_trial)
                    g_trial = self.eval_grad(x_trial)

                z_trial = prob.proj_D(x_trial - gamma * g_trial)
                res_trial = x_trial - z_trial
                fz_trial = self.eval_f(z_trial)

                # Upper model of f at z_trial (= FBE at x_trial, the nonsmooth term being 0 on D).
                fz_upper = fx_trial - ip(g_trial, res_trial) + 0.5 * alpha / gamma * ip(res_trial, res_trial)
                tol_gamma = 10 * np.finfo(float).eps * (1 + abs(fz_trial))

                # Upper model violated: halve gamma.  Below minimum_gamma no further halving (as in the reference
                # implementation, a warning is printed and the method goes on with that gamma).
                if fz_trial > fz_upper + tol_gamma and gamma >= minimum_gamma:
                    gamma *= 0.5
                    if gamma < minimum_gamma:
                        self.message('stepsize `gamma` became too small ({})'.format(gamma))
                    if self.iters > 0:
                        # The residual depends on gamma: reset the L-BFGS memory, restart from -residual.
                        s_hist.clear()
                        y_hist.clear()
                        rho_hist.clear()
                        d = -res
                    tau = 1.0
                    tau_backtracks = 0
                    continue

                fbe_trial = fz_upper
                if self.iters == 0 or fbe_trial <= threshold or tau_backtracks >= max_backtracks:
                    break
                tau = 0.0 if tau_backtracks >= max_backtracks - 1 else tau / 2
                tau_backtracks += 1

            # No copies: the arrays are never modified in place.
            if self.iters > 0:
                x_prev, res_prev = x, res
            x, z, res, fz, fbe = x_trial, z_trial, res_trial, fz_trial, fbe_trial
            gz = self.eval_grad(z)      # for the stopping criterion at z

            if self.iters > 0:
                s = x - x_prev
                y = res - res_prev
                if momentum:
                    a_k, b_k = self.model_coefficients(res, s, y)
                else:
                    sy = ip(s, y)
                    if sy > 0:          # curvature test of the reference L-BFGS update
                        s_hist.append(s)
                        y_hist.append(y)
                        rho_hist.append(1.0 / sy)
                        if len(s_hist) > memory:
                            s_hist.pop(0)
                            y_hist.pop(0)
                            rho_hist.pop(0)

            self.iters += 1
            if self.termination(z, gz, fz, time0):
                self.flag = 0
                break
            if self.check_budget(time0):
                break

        return z

    def model_coefficients(self, res, s, y):
        """
        momentum=True: (a, b) minimizing  q(a, b) = r^T d + 1/2 d^T B d,  d = -a r + b s,  on [a0/100, 10 a0] x
        [0, beta_max] (alpha_box), a0 = s^T s / s^T y, with  s^T B s = s^T y,  r^T B s = r^T y  and the Dai-Kou estimate
        r^T B r = dk_factor ||y||^2 / (s^T y) ||r||^2  (solvers.model.dk_qp).
        (1, 0) (the forward-backward direction -r) if s^T y <= 0 or r = 0.
        """
        ip = self.problem.inner_prod
        sy = ip(s, y)
        if not sy > 0:
            return 1.0, 0.0
        r2 = ip(res, res)
        if r2 == 0:
            return 1.0, 0.0
        a0 = min(max(ip(s, s) / sy, self.alpha_min), self.alpha_max)
        alo, ahi = alpha_box(a0, self.alpha_min, self.alpha_max)
        return dk_qp(r2, ip(res, s), ip(res, y), sy, ip(y, y), self.dk_factor, alo, ahi, self.beta_max)
