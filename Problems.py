from time import time

import numpy as np
import scipy.sparse as sp
from utils import sigmoid


class Problem:
    ''' "Abstract" class for problems '''
    
    def __init__(self):
        
        # set starting solution with default one
        self.x0 = self.default_x0()

    def f(self, x):
        '''objective function'''
        
        # abstract method
        pass


    def grad_f(self, x):
        '''gradient of objective function'''
        
        # abstract method
        pass


    def dist_D(self, x):
        '''compute distance from x to difficult set D'''
        
        # abstract method
        pass

    def get_x0(self):
        '''getter function for starting solution'''
        
        return np.copy(self.x0)
    
    def default_x0(self):
        '''return default starting solution for the problem'''
        
        # abstract method
        pass
    
    def set_x0(self,x):
        '''set new starting solution'''
        
        self.x0 = np.copy(x)

    def proj_D(self, x):
        '''projection operator onto difficult set D'''
        
        # abstract method
        pass

    def dist(self, x, y):
        '''distance between to points in variables space'''
        
        # distance is computed based on norm of variables spaces, specified in self.norm function 
        return self.norm(x-y)

    def norm(self, x):
        '''compute norm of point in variable space'''
        
        # default norm is Euclidean norm for vectors, Frobenius for matrices 
        return np.linalg.norm(x)

    def inner_prod(self, x, y):
        '''compute inner product of two points in variables space'''
        
        # abstract method
        pass

    

class VectorProblem(Problem):
    ''' "Abstract" class for problems with 1-D vectors variables'''
    
    def __init__(self):
        super().__init__()


    def inner_prod(self, x,y):
        '''inner product in vector space'''
        
        # standard dot product
        return np.dot(x,y)




class MatrixProblem(Problem):
    ''' "Abstract" class for problems with matrix variables'''
    
    def __init__(self):
        super().__init__()

    def inner_prod(self, x,y):
        '''compute Frobenius inner product'''
        
        return np.dot(x.flatten(),y.flatten())

    


class CardConstrProblem(VectorProblem):
    '''Sparsity constrained optimization problems'''
    
    def __init__(self, s):
        super().__init__()
        
        # bound of carsinality constraint
        self.s = s


    def l0(self,x, threshold=1e-6):
        '''compute l0 norm of vector x; variables such that |x_i|<threshold are considered zero'''
        
        return np.sum(np.abs(x) > threshold)



    def proj_D(self, x):
        '''projection onto the sparse set; set to zero the n-s smallest components in absolute value'''
        
        # number of problem variables
        n = x.shape[0]
        
        #number of variables to be set to zero
        n_zeros = n - self.s
        
        # initialize projection as zeros
        new_x = np.zeros(n)
        
        # partition variables vector in two groups: last n-s indices denote largest variables in absoulte value
        indices = np.argpartition(np.abs(x), n_zeros)
        
        # largest variables keep the value as the original point
        new_x[indices[n_zeros:]] = x[indices[n_zeros:]]
        
        #return projection
        return new_x




class SparseQuadraticProblem(CardConstrProblem):
    '''Quadratic problem with sparsity constraints'''
    
    def __init__(self, s, Q, c, lam=1):
        
        # Hessian matrix
        self.Q  = Q
        
        #linear coefficients
        self.c = c
        
        # trade-off coefficient
        self.lam = lam
        
        super().__init__(s)
        


    def f(self, x):
        '''compute 1/2 x^TQx + lambda*c^Tx'''
        
        return 0.5*np.dot(x, np.matmul(self.Q,x)) + self.lam*np.dot(x,self.c)


    def grad_f(self, x):
        '''gradient of f is given by Qx + lambda*c'''
        
        return np.matmul(self.Q,x) + self.lam*self.c

    def default_x0(self):
        '''default starting solution is the origin'''
        
        return np.zeros(len(self.c))

    

class SparseLogisticRegression(CardConstrProblem):
    '''Logistic regression with sparsity constraints'''
    
    def __init__(self, s, X, y, w0=None):
        
        # Data matrix
        self.X  = X
        
        # Labels vector
        self.y = y

        self.w0 = w0
        self.s = s
                
        super().__init__(s)
        

    def f(self, w):
        '''mean logistic loss computed in a numerically stable way.
        Compute the two branches separately to prevent overflow from
        evaluating both exponentials simultaneously.'''
        z = -self.y * (self.X @ w)
        
        loss = np.empty_like(z)
        pos = z > 0
        # branch where z>0: log(1+exp(z)) = log(exp(z)(1+exp(-z))) = z + log1p(exp(-z))
        if np.any(pos):
            zp = z[pos]
            loss[pos] = zp + np.log1p(np.exp(-zp))
        # branch where z<=0: log(1+exp(z)) = log1p(exp(z))
        if np.any(~pos):
            zn = z[~pos]
            loss[~pos] = np.log1p(np.exp(zn))
        
        return np.mean(loss)

    def grad_f(self, w):
        '''gradient of the logistic regression problem.
        Uses stable sigmoid implementation from utils to avoid overflow.'''
        d = self.X.shape[0]
        z = -self.y * (self.X @ w)
        frac = (-self.y) * sigmoid(z)
        return (self.X.T @ frac) / d

    def default_x0(self):
        '''default starting solution is the origin'''
        # number of features is second dimension of X
        if self.w0 is not None:
            return  self.proj_D(self.w0)
        else:
            return np.zeros(self.X.shape[1])




class LowRankProblem(MatrixProblem):
    '''Matrix optimization problem with low-rank constraints'''
    
    def __init__(self, s):
        super().__init__()
        
        # upper bound on solution rank
        self.s = s
    
    
    def rank(self,x):
        '''compute rank of matrix x'''
        
        return np.linalg.matrix_rank(x) 


    def proj_D(self, x):
        '''project matrix x onto low-rank space'''
        
        return self.svd_proj(x)

    def svd_proj(self,x):
        '''Projection onto the rank-s set.

        If s is much smaller than min(m, n), use truncated SVD to avoid computing
        the full spectrum. Fall back to full SVD when needed.
        '''

        m, n = x.shape
        r = min(m, n)

        # Degenerate and no-op cases.
        if self.s <= 0:
            return np.zeros_like(x)
        if self.s >= r:
            return np.array(x, copy=True)


        # For small target rank, truncated SVD is typically much cheaper.
        if self.s < r:
            try:
                U, SV, Vt = sp.linalg.svds(x, k=self.s, which='LM')
                order = np.argsort(SV)[::-1]
                U = U[:, order]
                SV = SV[order]
                Vt = Vt[order, :]
                self.U = U
                self.Vt = Vt
                return (U * SV) @ Vt
            except Exception:
                # Robust fallback for edge cases where iterative svds may fail.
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
        # allow passing either a sparse matrix or a dense ndarray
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
        self.obs_linear_idx = np.ravel_multi_index((self.obs_rows, self.obs_cols), self.shape)
        self.n_obs = self.obs_vals.size
        self.neg_obs_vals = -self.obs_vals
        self.neg_obs_vals_over_n = self.neg_obs_vals / self.n_obs if self.n_obs > 0 else self.neg_obs_vals

        super().__init__(s)

    def f(self, X):
        '''Mean logistic loss on observed entries.'''

        if self.n_obs == 0:
            return 0.0

        x_obs = np.take(X, self.obs_linear_idx)
        z = self.neg_obs_vals * x_obs
        return np.logaddexp(0.0, z).mean()

    def grad_f(self, X):
        '''Gradient of the mean logistic loss on observed entries.'''
        
        grad_flat = np.zeros(X.size, dtype=float)

        if self.n_obs == 0:
            return grad_flat.reshape(X.shape)

        x_obs = np.take(X, self.obs_linear_idx)
        z = self.neg_obs_vals * x_obs
        coeff = self.neg_obs_vals_over_n * sigmoid(z)
        grad_flat[self.obs_linear_idx] = coeff
        return grad_flat.reshape(X.shape)

    def default_x0(self):
        '''Default starting solution is the zero matrix.'''
        if self.seed is not None:
            np.random.seed(self.seed)
            return self.proj_D(np.random.randn(*self.shape) * 0.1)
            #return np.random.randn(*self.shape) * 0.1
        else:
            return np.zeros(self.shape)

    def dist2_C(self, x):
        '''No additional differentiable constraints.'''

        return 0

    def grad_dist2_C(self, x):
        '''Gradient of the null distance term.'''

        return np.zeros(self.shape)



