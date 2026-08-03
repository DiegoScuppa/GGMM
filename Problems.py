from time import time

import numpy as np
import scipy.sparse as sp
from utils import sigmoid


class Problem:
    '''Abstract base class for optimization problems.'''
    
    def __init__(self):
        
        # Initialize the starting point using the problem-specific default.
        self.x0 = self.default_x0()

    def f(self, x):
        '''Objective function.'''
        
        # Abstract method.
        pass

    def grad_f(self, x):
        '''Gradient of the objective function.'''
        
        # Abstract method.
        pass

    def dist_D(self, x):
        '''Distance from x to the difficult set D.'''
        
        # Abstract method.
        pass

    def get_x0(self):
        '''Return a copy of the starting point.'''
        
        return np.copy(self.x0)
    
    def default_x0(self):
        '''Return the default starting point for the problem.'''
        
        # Abstract method.
        pass
    
    def set_x0(self,x):
        '''Set a new starting point.'''
        
        self.x0 = np.copy(x)

    def proj_D(self, x):
        '''Projection operator onto the difficult set D.'''
        
        # Abstract method.
        pass

    def dist(self, x, y):
        '''Distance between two points in the variable space.'''
        
        # The distance follows the norm defined by self.norm.
        return self.norm(x-y)

    def norm(self, x):
        '''Norm in the variable space.'''
        
        # Default to the Euclidean norm for vectors and the Frobenius norm for matrices.
        return np.linalg.norm(x)

    def inner_prod(self, x, y):
        '''Inner product of two points in the variable space.'''
        
        # Abstract method.
        pass

    
class VectorProblem(Problem):
    '''Abstract base class for problems with vector-valued variables.'''
    
    def __init__(self):
        super().__init__()

    def inner_prod(self, x,y):
        '''Inner product in a vector space.'''
        
        # Standard dot product.
        return np.dot(x,y)


class MatrixProblem(Problem):
    '''Abstract base class for problems with matrix-valued variables.'''
    
    def __init__(self):
        super().__init__()

    def inner_prod(self, x,y):
        '''Frobenius inner product.'''
        
        return np.dot(x.flatten(),y.flatten())

    
class CardConstrProblem(VectorProblem):
    '''Optimization problems with sparsity constraints.'''
    
    def __init__(self, s):
        super().__init__()
        
        # Sparsity level of the cardinality constraint.
        self.s = s

    def l0(self,x, threshold=1e-6):
        '''Compute the l0 norm of x using a small zero threshold.'''
        
        return np.sum(np.abs(x) > threshold)

    def proj_D(self, x):
        '''Projection onto the sparse set.

        The smallest n-s entries in absolute value are set to zero.
        '''
        
        # Number of variables.
        n = x.shape[0]
        
        # Number of entries to remove.
        n_zeros = n - self.s
        
        # Start from the zero vector and keep only the largest entries.
        new_x = np.zeros(n)
        
        # Partition the indices so that the largest entries come last.
        indices = np.argpartition(np.abs(x), n_zeros)
        
        # Preserve the largest entries and zero out the rest.
        new_x[indices[n_zeros:]] = x[indices[n_zeros:]]
        
        # Return the projected vector.
        return new_x


class SparseQuadraticProblem(CardConstrProblem):
    '''Quadratic problem with sparsity constraints.'''
    
    def __init__(self, s, Q, c, lam=1):
        
        # Hessian matrix.
        self.Q  = Q
        
        # Linear coefficients.
        self.c = c
        
        # Trade-off coefficient.
        self.lam = lam
        
        super().__init__(s)
        
    def f(self, x):
        '''Compute 1/2 x^T Q x + lambda * c^T x.'''
        
        return 0.5*np.dot(x, np.matmul(self.Q,x)) + self.lam*np.dot(x,self.c)

    def grad_f(self, x):
        '''Gradient of f: Qx + lambda * c.'''
        
        return np.matmul(self.Q,x) + self.lam*self.c

    def default_x0(self):
        '''Default starting point is the origin.'''
        
        return np.zeros(len(self.c))
    

class SparseLogisticRegression(CardConstrProblem):
    '''Logistic regression with sparsity constraints.'''
    
    def __init__(self, s, X, y, w0=None):
        
        # Data matrix.
        self.X  = X
        
        # Labels vector.
        self.y = y

        self.w0 = w0
        self.s = s
                
        super().__init__(s)
        

    def f(self, w):
        '''Mean logistic loss computed in a numerically stable way.

        The two branches are evaluated separately to avoid overflow from
        computing both exponentials on the full vector.
        '''
        z = -self.y * (self.X @ w)
        
        loss = np.empty_like(z)
        pos = z > 0
        # For z > 0: log(1 + exp(z)) = z + log1p(exp(-z)).
        if np.any(pos):
            zp = z[pos]
            loss[pos] = zp + np.log1p(np.exp(-zp))
        # For z <= 0: log(1 + exp(z)) = log1p(exp(z)).
        if np.any(~pos):
            zn = z[~pos]
            loss[~pos] = np.log1p(np.exp(zn))
        
        return np.mean(loss)

    def grad_f(self, w):
        '''Gradient of the logistic regression objective.

        Uses the stable sigmoid implementation from utils to avoid overflow.
        '''
        d = self.X.shape[0]
        z = -self.y * (self.X @ w)
        frac = (-self.y) * sigmoid(z)
        return (self.X.T @ frac) / d

    def default_x0(self):
        '''Default starting point is the origin.'''
        # The number of features is the second dimension of X.
        if self.w0 is not None:
            return  self.proj_D(self.w0)
        else:
            return np.zeros(self.X.shape[1])


class LowRankProblem(MatrixProblem):
    '''Matrix optimization problem with low-rank constraints.'''
    
    def __init__(self, s):
        super().__init__()
        
        # Upper bound on the solution rank.
        self.s = s
        
    def rank(self,x):
        '''Rank of matrix x.'''
        
        return np.linalg.matrix_rank(x) 

    def proj_D(self, x):
        '''Project matrix x onto the low-rank space.'''
        
        return self.svd_proj(x)

    def svd_proj(self,x):
        '''Projection onto the rank-s set.

        If s is much smaller than min(m, n), use truncated SVD to avoid computing
        the full spectrum. Fall back to full SVD when needed.
        '''

        m, n = x.shape
        r = min(m, n)

        # Handle degenerate and no-op cases first.
        if self.s <= 0:
            return np.zeros_like(x)
        if self.s >= r:
            return np.array(x, copy=True)

        # For small target rank, truncated SVD is typically cheaper.
        if self.s < r:
            try:
                # Keep only the leading singular triplets and store the factors
                # needed later by the SVD-based stopping criterion.
                U, SV, Vt = sp.linalg.svds(x, k=self.s, which='LM')
                order = np.argsort(SV)[::-1]
                U = U[:, order]
                SV = SV[order]
                Vt = Vt[order, :]
                self.U = U
                self.Vt = Vt
                return (U * SV) @ Vt
            except Exception:
                # Fall back to the full SVD if the iterative solver fails.
                pass

        U, SV, Vt = np.linalg.svd(x, full_matrices=False)
        self.U = U[:, :self.s]
        self.Vt = Vt[:self.s, :]
        return (U[:, :self.s] * SV[:self.s]) @ Vt[:self.s, :]


class OneBitMatrixCompletion(LowRankProblem):
    '''Low-rank 1-bit matrix completion.

    The observed matrix is assumed to contain values in {+1, -1} at the
    observed entries and zeros elsewhere. The objective is the mean logistic
    loss over the observed entries only.
    '''

    def __init__(self, s, Y, seed=None):
        # Allow passing either a sparse matrix or a dense ndarray.
        if isinstance(Y, dict) and 'X' in Y:
            Y = Y['X']

        self.Y = Y.tocsr() if sp.issparse(Y) else np.array(Y, dtype=float)
        self.seed = seed
        self.s = s

        if sp.issparse(self.Y):
            Ycoo = self.Y.tocoo()
            self.obs_rows = Ycoo.row
            self.obs_cols = Ycoo.col
            self.obs_vals = Ycoo.data.astype(float)
            self.shape = self.Y.shape
        else:
            obs = np.nonzero(self.Y)
            self.obs_rows = obs[0]
            self.obs_cols = obs[1]
            self.obs_vals = self.Y[obs].astype(float)
            self.shape = self.Y.shape

        # Cache flattened observed indices and constants used in f/grad_f.
        # This avoids recomputing the observed-entry mask at every iteration.
        self.obs_linear_idx = np.ravel_multi_index((self.obs_rows, self.obs_cols), self.shape)
        self.n_obs = self.obs_vals.size
        self.neg_obs_vals = -self.obs_vals
        self.neg_obs_vals_over_n = self.neg_obs_vals / self.n_obs if self.n_obs > 0 else self.neg_obs_vals

        super().__init__(s)

    def f(self, X):
        '''Mean logistic loss on the observed entries.'''

        if self.n_obs == 0:
            return 0.0

        # Evaluate the loss only on the observed entries.
        x_obs = np.take(X, self.obs_linear_idx)
        z = self.neg_obs_vals * x_obs
        return np.logaddexp(0.0, z).mean()

    def grad_f(self, X):
        '''Gradient of the mean logistic loss on the observed entries.'''
        
        grad_flat = np.zeros(X.size, dtype=float)

        if self.n_obs == 0:
            return grad_flat.reshape(X.shape)

        # The gradient is nonzero only at observed positions.
        x_obs = np.take(X, self.obs_linear_idx)
        z = self.neg_obs_vals * x_obs
        coeff = self.neg_obs_vals_over_n * sigmoid(z)
        grad_flat[self.obs_linear_idx] = coeff
        return grad_flat.reshape(X.shape)

    def default_x0(self):
        '''Default starting point is the zero matrix.'''
        if self.seed is not None:
            # Use a small random initialization and project it back to the constraint set.
            np.random.seed(self.seed)
            return self.proj_D(np.random.randn(*self.shape) * 0.1)
        else:
            return np.zeros(self.shape)

    def dist2_C(self, x):
        '''No additional differentiable constraints.'''

        return 0

    def grad_dist2_C(self, x):
        '''Gradient of the null distance term.'''

        return np.zeros(self.shape)