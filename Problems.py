"""
Optimization problems  min f(x)  s.t.  x in D,  with D a nonconvex set with an easy projection:

    SparseQuadraticProblem     0.5 x^T Q x + c^T x,                    ||x||_0 <= s
    SparseLogisticRegression   mean logistic loss + lam/2 ||w||^2,     ||w||_0 <= s
    SparsePhaseRetrieval       1/(4m) sum_i ((a_i^T x)^2 - b_i)^2,     ||x||_1 = R
    OneBitMatrixCompletion     logistic loss on the observed entries
                               + lam/2 ||X||_F^2,                      rank(X) <= s

Every problem provides f, grad_f, proj_D, inner_prod, norm, the starting point x0 and a type:
    'cardinality' : ||x||_0 <= s (attribute s), also proj_D_metric (projection in a diagonal metric);
    'matrix'      : rank(X) <= s, proj_D stores the factors U, S, Vt of the projection;
    'l1_sphere'   : ||x||_1 = R, stationarity(x, g) (stopping measure) and tangent_coords(x, v) (reduced space of
                    GGMM: tangent space of the face of x).
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg  # noqa: F401  (sp.linalg.svds)


def sigmoid(z):
    """Numerically stable sigmoid 1 / (1 + exp(-z))."""
    z = np.array(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    out[neg] = np.exp(z[neg]) / (1.0 + np.exp(z[neg]))
    return out


# ----------------------------------------------------------------------
# Base classes
# ----------------------------------------------------------------------

class Problem:
    """Abstract problem: f, grad_f, proj_D, inner_prod and default_x0 are implemented by the subclasses."""

    type = None
    s = None

    def __init__(self):
        self.x0 = self.default_x0()

    def f(self, x):
        raise NotImplementedError

    def grad_f(self, x):
        raise NotImplementedError

    def proj_D(self, x):
        raise NotImplementedError

    def default_x0(self):
        raise NotImplementedError

    def get_x0(self):
        return np.copy(self.x0)

    def norm(self, x):
        """Euclidean norm (Frobenius for matrices)."""
        return np.linalg.norm(x)

    def inner_prod(self, x, y):
        raise NotImplementedError


class VectorProblem(Problem):

    def inner_prod(self, x, y):
        return np.dot(x, y)


class MatrixProblem(Problem):

    def inner_prod(self, x, y):
        """Frobenius inner product (ravel: no copy for contiguous arrays, unlike flatten)."""
        return np.dot(x.ravel(), y.ravel())


# ----------------------------------------------------------------------
# Cardinality constraint ||x||_0 <= s
# ----------------------------------------------------------------------

class CardConstrProblem(VectorProblem):

    type = 'cardinality'

    def __init__(self, s):
        self.s = s
        super().__init__()

    def proj_D(self, x):
        """Keeps the s largest entries in absolute value and sets the others to zero."""
        n = x.shape[0]
        n_zeros = n - self.s
        new_x = np.zeros(n)
        indices = np.argpartition(np.abs(x), n_zeros)
        new_x[indices[n_zeros:]] = x[indices[n_zeros:]]
        return new_x

    def proj_D_metric(self, x, w):
        """
        Projection in the metric H^{-1}, H = diag(w) > 0:  argmin_{||y||_0 <= s} sum_i (y_i - x_i)^2 / w_i,
        i.e. keeps the s entries with the largest x_i^2 / w_i (weighted hard thresholding).
        """
        n = x.shape[0]
        n_zeros = n - self.s
        new_x = np.zeros(n)
        indices = np.argpartition(x * x / w, n_zeros)
        new_x[indices[n_zeros:]] = x[indices[n_zeros:]]
        return new_x


class SparseQuadraticProblem(CardConstrProblem):
    """min 0.5 x^T Q x + c^T x  s.t. ||x||_0 <= s,  x0 = 0."""

    def __init__(self, s, Q, c):
        self.Q = Q
        self.c = c
        super().__init__(s)

    def f(self, x):
        return 0.5 * np.dot(x, np.matmul(self.Q, x)) + np.dot(x, self.c)

    def grad_f(self, x):
        return np.matmul(self.Q, x) + self.c

    def default_x0(self):
        return np.zeros(len(self.c))


class SparseLogisticRegression(CardConstrProblem):
    """
        min  1/n sum_i log(1 + exp(-y_i x_i^T w)) + lam/2 ||w||^2   s.t.  ||w||_0 <= s,   w0 = 0.

    The l2 term guarantees that a minimizer exists: without it, when the data restricted to some s features
    are linearly separable (typical with n << p, e.g. colon-cancer, duke, leu) the infimum 0 is not attained
    and ||w|| diverges.  lam=None uses lam = 1/n, i.e. the default C = 1 of LIBLINEAR / scikit-learn
    (min 1/2 ||w||^2 + C sum_i loss_i, divided by n).  lam=0 gives the unregularized problem.
    """

    def __init__(self, s, X, y, lam=None):
        self.X = X
        self.y = y
        self.lam = 1.0 / X.shape[0] if lam is None else lam
        super().__init__(s)

    def f(self, w):
        # log(1 + exp(z)) = z + log1p(exp(-z)) for z > 0, log1p(exp(z)) otherwise (no overflow).
        z = -self.y * (self.X @ w)
        loss = np.empty_like(z)
        pos = z > 0
        if np.any(pos):
            zp = z[pos]
            loss[pos] = zp + np.log1p(np.exp(-zp))
        if np.any(~pos):
            loss[~pos] = np.log1p(np.exp(z[~pos]))
        return np.mean(loss) + 0.5 * self.lam * np.dot(w, w)

    def grad_f(self, w):
        z = -self.y * (self.X @ w)
        frac = (-self.y) * sigmoid(z)
        return (self.X.T @ frac) / self.X.shape[0] + self.lam * w

    def default_x0(self):
        return np.zeros(self.X.shape[1])


# ----------------------------------------------------------------------
# l1 sphere ||x||_1 = R
# ----------------------------------------------------------------------

def proj_l1_sphere(y, R):
    """
    A projection of y onto the l1 sphere {||x||_1 = R} (nonconvex set, boundary of the cross-polytope):
      ||y||_1 > R : projection onto the l1 ball (soft thresholding, threshold by sorting, Duchi et al. 2008);
      ||y||_1 < R : y + (R - ||y||_1)/n sign(y), sign(0) = +1 (closest face hyperplane: the one of the orthant of y,
                    at distance (R - ||y||_1)/sqrt(n); the point stays in that orthant);
      ||y||_1 = R : y.
    """
    a = np.abs(y)
    n1 = a.sum()
    if n1 > R:
        u = np.sort(a)[::-1]
        css = np.cumsum(u) - R
        k = np.nonzero(u * np.arange(1, u.size + 1) > css)[0][-1]
        tau = css[k] / (k + 1.0)
        return np.sign(y) * np.maximum(a - tau, 0.0)
    if n1 < R:
        return y + (R - n1) / y.size * np.where(y >= 0, 1.0, -1.0)
    return np.array(y, copy=True)


class L1SphereProblem(VectorProblem):
    """
    Base class for  min f(x)  s.t.  ||x||_1 = R  (self.R set by the subclass).  D is the boundary of the
    cross-polytope: not a manifold (corners where entries vanish), but with an easy projection (proj_l1_sphere).

    Stationarity (B-stationarity, regular normal cone): with S = support of x, s = sign(x_S),
        g_S = lam_x s   and   ||g_{S^c}||_inf <= -lam_x,    lam_x = mean(s * g_S)
    (if S^c is empty only the first condition: locally D is the hyperplane s^T x = R).  Measure: the larger of
    ||g_S - lam_x s||_inf and max(0, ||g_{S^c}||_inf + lam_x).  Reduced space at x: tangent space of the face,
    {v : v_{S^c} = 0, s^T v_S = 0}.
    """

    type = 'l1_sphere'
    SUPP_TOL = 1e-9     # relative to max|x_i|

    def proj_D(self, x):
        return proj_l1_sphere(x, self.R)

    def _support(self, x):
        a = np.abs(x)
        return a > self.SUPP_TOL * max(a.max(), 1e-300)

    def tangent_proj(self, x, v):
        """
        Orthogonal projection of v onto the tangent space of the face of x (zero off the support S).  v can also be
        a 2-D array: each row is projected.
        """
        out = np.zeros_like(v)
        S = self._support(x)
        sg = np.sign(x[S])
        vS = v[..., S]
        out[..., S] = vS - np.multiply.outer(vS @ sg / sg.size, sg)
        return out

    def tangent_coords(self, x, v):
        """Reduced coordinates: the full-size projection onto the tangent space of the face of x."""
        return self.tangent_proj(x, v)

    def stationarity(self, x, g):
        S = self._support(x)
        sg = np.sign(x[S])
        gS = g[S]
        lam = np.dot(sg, gS) / sg.size
        meas = np.max(np.abs(gS - lam * sg))
        if not np.all(S):
            meas = max(meas, np.max(np.abs(g[~S])) + lam)
        return meas


class SparsePhaseRetrieval(L1SphereProblem):
    """
    Sparse (real) phase retrieval with known l1 norm:

        min  f(x) = 1/(4m) sum_i ((a_i^T x)^2 - b_i)^2   s.t.  ||x||_1 = R,

    b_i = (a_i^T x_nat)^2 noiseless intensity measurements of a k-sparse signal x_nat (Gaussian nonzeros on a random
    support, ||x_nat||_2 = 1), a_i ~ N(0, I_n), m measurements, R = ||x_nat||_1.  f is a nonconvex quartic, the global
    minimizers are +-x_nat (f = 0).  grad f = A^T ((u^2 - b) u) / m, u = A x: two products with A, O(mn).
    x0: projection of a Gaussian vector (seed), i.e. a random start (no spectral initialization).
    A and x_nat are generated from the seed (no data file).
    """

    def __init__(self, n, m, k, seed=0):
        self.n, self.m, self.k, self.seed = n, m, k, seed
        rng = np.random.RandomState([seed, n, m, k])
        self.A = rng.randn(m, n)
        x = np.zeros(n)
        supp = rng.choice(n, k, replace=False)
        x[supp] = rng.randn(k)
        self.x_nat = x / np.linalg.norm(x)
        self.b = (self.A @ self.x_nat)**2
        self.R = float(np.abs(self.x_nat).sum())
        super().__init__()

    def f(self, x):
        u = self.A @ x
        r = u * u - self.b
        return 0.25 * np.dot(r, r) / self.m

    def grad_f(self, x):
        u = self.A @ x
        return self.A.T @ ((u * u - self.b) * u) / self.m

    def default_x0(self):
        return self.proj_D(np.random.RandomState([self.seed, self.n, self.m, self.k, 1]).randn(self.n))


# ----------------------------------------------------------------------
# Rank constraint rank(X) <= s
# ----------------------------------------------------------------------

class LowRankProblem(MatrixProblem):
    """
    Rank constraint.  proj_D stores the factors U (m x s), S (s) and Vt (s x n) of the last projection, i.e. of
    the current iterate, and the projection itself (last_proj): they are used by the stopping criterion and by the
    reduced space of GGMM.
    """

    type = 'matrix'
    U = S = Vt = last_proj = None

    def __init__(self, s):
        self.s = s
        super().__init__()

    def proj_D(self, x):
        """
        Truncated SVD (ARPACK), full SVD if ARPACK fails.  Starting vector of ARPACK: the sum of the singular vectors
        of the previous projection (consecutive points of a run are close), a fixed random vector at the first
        projection (deterministic runs).
        """
        m, n = x.shape
        r = min(m, n)
        if self.s <= 0:
            return np.zeros_like(x)
        if self.s >= r:
            return np.array(x, copy=True)

        U_prev, Vt_prev = self.U, self.Vt
        try:
            # svds works on x^T x (n <= m) or x x^T (m < n): v0 has length min(m, n).
            v0 = None
            prev = Vt_prev if n <= m else (U_prev.T if U_prev is not None else None)
            if prev is not None and prev.shape == (self.s, r) and np.all(np.isfinite(prev)):
                v0 = prev.sum(axis=0)
                if not np.linalg.norm(v0) > 0:
                    v0 = None
            if v0 is None:
                v0 = getattr(self, '_svds_v0', None)
                if v0 is None or v0.size != r:
                    v0 = np.random.RandomState(0).randn(r)
                    self._svds_v0 = v0
            U, SV, Vt = sp.linalg.svds(x, k=self.s, which='LM', v0=v0)
            order = np.argsort(SV)[::-1]
            U, SV, Vt = U[:, order], SV[order], Vt[order, :]
        except Exception:
            U, SV, Vt = np.linalg.svd(x, full_matrices=False)
            U, SV, Vt = U[:, :self.s], SV[:self.s], Vt[:self.s, :]
        self.U, self.S, self.Vt = U, SV, Vt
        self.last_proj = (U * SV) @ Vt
        return self.last_proj


class OneBitMatrixCompletion(LowRankProblem):
    """
        min  sum_{(i,j) in Omega} log(1 + exp(-Y_ij X_ij)) + lam/2 ||X||_F^2   s.t.  rank(X) <= s,   X0 = 0.

    Y (sparse) has entries in {+1, -1} on the observed set Omega and 0 elsewhere.  The regularization guarantees that a
    minimizer exists: without it, whenever a rank-s matrix reproduces all the observed signs (always the case for the
    synthetic instances, sign(U V^T) with rank s) the infimum 0 is not attained and ||X|| diverges.
    """

    def __init__(self, s, Y, lam):
        self.Y = sp.csr_matrix(Y)
        Ycoo = self.Y.tocoo()
        self.shape = self.Y.shape
        # Flattened indices of the observed entries and -Y_ij on them, used by f and grad_f.
        self.obs_linear_idx = np.ravel_multi_index((Ycoo.row, Ycoo.col), self.shape)
        self.n_obs = self.obs_linear_idx.size
        self.neg_obs_vals = -Ycoo.data.astype(float)
        self.lam = lam
        super().__init__(s)

    def f(self, X):
        reg = 0.5 * self.lam * np.dot(X.ravel(), X.ravel()) if self.lam else 0.0
        if self.n_obs == 0:
            return reg
        z = self.neg_obs_vals * np.take(X, self.obs_linear_idx)
        return np.logaddexp(0.0, z).sum() + reg

    def grad_f(self, X):
        if self.lam:
            grad_flat = np.multiply(np.ravel(X), self.lam, dtype=float)     # one pass, new array
        else:
            grad_flat = np.zeros(X.size, dtype=float)
        if self.n_obs == 0:
            return grad_flat.reshape(X.shape)
        z = self.neg_obs_vals * np.take(X, self.obs_linear_idx)
        grad_flat[self.obs_linear_idx] += self.neg_obs_vals * sigmoid(z)
        return grad_flat.reshape(X.shape)

    def default_x0(self):
        return np.zeros(self.shape)
