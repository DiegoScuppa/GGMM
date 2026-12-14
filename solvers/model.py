"""
Two-dimensional quadratic model of the momentum methods (GGMM and PANOC+ with momentum).

Given a vector g (gradient or residual), the last step s and y (difference of the last two gradients or residuals),
the initial coefficients (a, b) of the direction  d = -a g + b s  minimize

    q(a, b) = <g, d> + 1/2 <d, B d>

on a box [alo, ahi] x [0, beta_max], with B a matrix satisfying the secant equation B s = y, so that

    s^T B s = s^T y,   g^T B s = g^T y,

and g^T B g estimated as in Dai, Kou (Sci. China Math. 2016, BBCG3):

    g^T B g ~ lambda ||y||^2 / (s^T y) ||g||^2,   lambda = dk_factor > 1.

By Cauchy-Schwarz, (g^T y)^2 <= ||g||^2 ||y||^2, the 2x2 Hessian of q is then positive definite:
gBg sBs - gBs^2 >= (lambda - 1) ||y||^2 ||g||^2 > 0.  No matrix and no pair (s_i, y_i) is stored.
"""

import numpy as np


def alpha_box(alpha0, alpha_min, alpha_max):
    """Interval of the stepsize a in the 2D model: [alpha0/100, 10 alpha0], safeguarded by [alpha_min, alpha_max]."""
    return max(0.01 * alpha0, alpha_min), min(10.0 * alpha0, alpha_max)


def box_qp(g2, gs, gBg, gBs, sBs, alo, ahi, bmax):
    """
    Minimizer of the convex quadratic  q(a,b) = -a g2 + b gs + 1/2 (a^2 gBg - 2 a b gBs + b^2 sBs)
    on [alo, ahi] x [0, bmax]  (gBg > 0, sBs > 0).

    The unconstrained minimizer  a* = (g2 sBs - gs gBs) / (gBg sBs - gBs^2),  b* = (a* gBs - gs) / sBs
    is the solution if it lies in the box.  Otherwise the solution is on the boundary and, q being convex,
    it is the best of the minimizers on the four edges:
        a = alo, ahi :  b = clip((a gBs - gs) / sBs, 0, bmax)
        b = 0, bmax  :  a = clip((g2 + b gBs) / gBg, alo, ahi)
    """
    def q(a, b):
        return -a * g2 + b * gs + 0.5 * (a * a * gBg - 2 * a * b * gBs + b * b * sBs)

    det = gBg * sBs - gBs * gBs
    if det > 1e-14 * gBg * sBs:
        a = (g2 * sBs - gs * gBs) / det
        b = (a * gBs - gs) / sBs
        if alo <= a <= ahi and 0.0 <= b <= bmax:
            return a, b
    cands = [(a, float(np.clip((a * gBs - gs) / sBs, 0.0, bmax))) for a in (alo, ahi)]
    cands += [(float(np.clip((g2 + b * gBs) / gBg, alo, ahi)), b) for b in (0.0, bmax)]
    return min(cands, key=lambda cand: q(cand[0], cand[1]))


def dk_qp(g2, gs, gy, sy, y2, dk_factor, alo, ahi, bmax):
    """
    (a, b) of the 2D model with the Dai-Kou estimate:  gBg = dk_factor y2 / sy g2,  gBs = gy,  sBs = sy
    (g2 = ||g||^2, gs = g^T s, gy = g^T y, sy = s^T y > 0, y2 = ||y||^2 > 0), on [alo, ahi] x [0, bmax].
    """
    return box_qp(g2, gs, dk_factor * y2 / sy * g2, gy, sy, alo, ahi, bmax)
