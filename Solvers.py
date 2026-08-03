import numpy as np
from time import time


class Solver:

        
    def __init__(self, problem, type=None, momentum=True, panoc=False, tol=1e-4, timelimit=600, max_iters=1e9, linesearch="max", M=10, p=0.1, c=1e-5, a=0, tau=1e-7, delta=0.5, alpha_min=1e-6, alpha_max=1e6, alpha_init=1.0, alpha_lim=1e-12, beta_max=1e6, store=False, debug=False):
        
        # Retrieve the initial point from the problem instance.
        self.x = problem.get_x0()
                  
        # Store the problem to be solved.
        self.problem = problem
        # Select the stopping criterion.
        # 'cardinality' is used for sparse problems, 'matrix' for low-rank matrix constraints.
        # If no type is provided, fall back to function-value progress.
        if type == 'cardinality':
            self.stopping = 'bf'
        elif type == 'matrix':
            self.stopping = 'svd'
        else:
            self.stopping = None

        # Enable or disable momentum in the spectral-gradient method.
        self.momentum = momentum

        # Switch to the PANOC+ variant instead of GGMM.
        self.panoc = panoc 

        # Tolerance used by the stopping condition.
        self.tol = tol 
        
        # Maximum number of outer iterations.
        self.max_iters = max_iters

        # Time limit for the run, in seconds.
        self.timelimit = timelimit

        # Line-search strategy.
        # 'max' uses a memory window, 'average' uses an exponential moving average,
        # and 'monotone' uses the current objective value only.
        self.linesearch = linesearch 

        # Store traces useful for debugging and plotting.
        self.store = store
        
        # Print progress information while solving.
        self.debug = debug 
               
        # Algorithm parameters.
        self.M = M  # Memory size for the max-type nonmonotone line search.
        self.p = p  # Weight for the average-type nonmonotone line search.
        self.c = c  # Armijo parameter.
        self.a = a  # Momentum decay exponent in GGMM.
        self.tau = tau  # Threshold used in the GGMM momentum update.
        self.alpha_min = alpha_min  # Minimum safeguarded stepsize.
        self.alpha_max = alpha_max  # Maximum safeguarded stepsize.
        self.alpha_init = alpha_init  # Initial stepsize for the first iteration.
        self.alpha_lim = alpha_lim  # Lower bound before declaring line-search failure.
        self.delta = delta  # Backtracking contraction factor.
        self.beta_max = beta_max  # Maximum momentum parameter.
        
        # initialize counters
        self.iters = 0
        self.time_proj = 0
        self.inner_iters = 0 
        self.ff = []
        self.nn = []
        self.tt = []
        self.alphas = []
        self.betas = []


    def solve(self):
        
        # Start measuring runtime.
        tic = time()

        if self.panoc:
            self.x, _ =  self.panocplus(self.x)
        else:
            self.x, _ =  self.ggmm(self.x)

        # Optional debug output.
        if self.debug:
            print('time_proj', self.time_proj)

        # Always print the final summary.
        print('f(y*) = {}, flag = {}, time = {}, iters = {}, inner_iters = {}'.format(self.problem.f(self.x), self.flag, time()-tic, self.iters, self.inner_iters))

        # Return the final objective value, time and iteration counts.
        return {'f':self.problem.f(self.x),'t':time()-tic,'sol':self.x,'iters': self.iters, 'inner_iters': self.inner_iters, 'flag': self.flag}


    def termination(self,x,g,f,past,time0):
        # Check the selected stopping criterion.
        
        if self.stopping == 'bf':
            support = np.where(np.abs(x)>1e-7)[0]          
            if np.size(support) < self.problem.s:
                bf = np.linalg.norm(g,ord=np.inf)
            else:
                bf = np.linalg.norm(g[support],ord=np.inf)
            self.nn.append(bf) if self.store else None
            check = (bf < self.tol)
   
        elif self.stopping == 'svd':
            U = self.problem.U
            Ut = np.transpose(U)
            UUtg = U @ Ut @ g
            Vt = self.problem.Vt
            V = np.transpose(Vt)
            VVt = V @ Vt
            g_proj = UUtg + (g - UUtg) @ VVt 
            norm_g_proj = np.linalg.norm(g_proj, ord=np.inf)
            self.nn.append(norm_g_proj) if self.store else None
            check = (norm_g_proj < self.tol)
        
        else:
            check = (np.max(past) - np.min(past[:] + [f]) < self.tol)
        
        self.ff.append(f) if self.store else None
        self.tt.append(time() - time0) if self.store else None
        return check


    def ggmm(self,x0):

        # Work on a copy of the starting point.
        x = np.copy(x0)
        # Local aliases for readability.
        tau = self.tau
        momentum = self.momentum
        linesearch = self.linesearch
        M = self.M
        p = self.p
        alpha_min = self.alpha_min
        alpha_max = self.alpha_max
        alpha_init = self.alpha_init
        alpha_lim = self.alpha_lim
        beta_max = self.beta_max
        a = self.a
        c = self.c
        delta = self.delta
        time_limit = self.timelimit
        store = self.store
        max_iters = self.max_iters 

        # Initial gradient, function value and line-search memory.
        g = self.problem.grad_f(x)
        f = self.problem.f(x)
        # 'past' stores the values used by the nonmonotone stopping test and line search.
        past = [f]
        mu = f
        
        time0 = time()
        
        # Main GGMM loop.
        while True:

            # Reset the tentative stepsize.
            alpha0 = alpha_init
            beta0 = 0.
            
            if self.iters > 0:
                # Update the spectral stepsize and momentum parameter from the previous step.
                s = x - x_prev
                y = g - g_prev
                sy = self.problem.inner_prod(s, y)

                if sy > 0: 
                    eps = 1e-12
                    snorm = self.problem.norm(s)
                    alpha0 = snorm**2 / (sy + eps)  # Barzilai-Borwein spectral stepsize.
                    alpha0 = max(alpha_min, min(alpha0, alpha_max))  # Safeguard the stepsize.
     
                    if momentum:
                        gs = self.problem.inner_prod(g, s)
                        gy = self.problem.inner_prod(g, y)
                        y2 = self.problem.inner_prod(y, y)
                        gnorm = self.problem.norm(g)
                        # Hager-Zhang-style momentum estimate.
                        beta0 = max(0, min(beta_max, gy / (sy + eps) - 2 * y2 / (sy + eps)**2 * gs))
                        # Apply a conservative safeguard to the momentum term.
                        beta0 = alpha0 * max(0.01, -gs / (gnorm * snorm + eps)) * beta0

            self.alphas.append(alpha0) if store else None
            self.betas.append(beta0) if store else None
            alpha = alpha0  # Initialize the line search from the spectral stepsize.

            # Projected-gradient line search.
            while True:

                self.inner_iters += 1
                z = x - alpha * g

                if beta0 > 0:  # Add momentum only when it is active.
                    beta = beta0 * (max(0, alpha-tau) / (alpha0-tau))**(1+a)
                    z += beta * s 
                    
                tic = time()
                
                # Project onto the hard constraint set D.
                x_trial = self.problem.proj_D(z)

                self.time_proj += time() - tic

                # Accept the step when the Armijo condition is satisfied.
                
                f_trial = self.problem.f(x_trial)

                if f_trial <= mu - 0.5*c / alpha * self.problem.inner_prod(x_trial-x,x_trial-x) or alpha*delta < alpha_lim:
                
                    x_prev = np.copy(x)
                    g_prev = np.copy(g)
                    g = self.problem.grad_f(x_trial)
                    x = np.copy(x_trial)
                    f = f_trial
                    break
                                        
                # Otherwise backtrack.
                else:
                    alpha = alpha * delta
    
            if alpha * delta < alpha_lim:
                # Stop if the stepsize becomes too small.
                print('Stepsize alpha became too small ({})'.format(alpha))
                self.flag = 3
                break
            
            self.iters += 1
            if self.iters >= max_iters:
                # Stop if the maximum number of iterations is reached.
                print('Maximum iterations reached')
                self.flag = 2
                break

            if time() - time0 > time_limit:
                # Stop if the time limit is exceeded.
                print('Time limit exceeded at iteration {}'.format(self.iters))
                self.flag = 1
                break          

            if self.termination(x,g,f,past,time0):
                # Stop once the selected termination criterion is met.
                self.flag = 0
                break
            
            # Update the nonmonotone reference value.
            if linesearch == 'max':    
                # Keep a short memory of past objective values.
                past.append(f) 
                # Drop the oldest entry when the memory window is full.
                if len(past) > M:
                    past.pop(0)
                mu = np.max(past)
            elif linesearch == 'average':
                # Exponential moving average of past objective values.
                mu = (1-p)*mu + p*f
            else:  # Monotone line search.
                mu = f
        
        # Return the final iterate.
        return x, 0
    

    def panocplus(self, x0):

        # PANOC+ variant with two direction modes:
        # - with momentum: use a momentum-like direction
        # - otherwise: use an L-BFGS direction built from the residual
    
        alpha = 0.95
        beta = 0.5
        minimum_gamma = 1e-7
        max_backtracks = 20
        memory = max(1, self.M)
        momentum = self.momentum
        beta_max = self.beta_max
        store = self.store

        time_limit = self.timelimit
        time0 = time()

        x = np.copy(x0)
        z = np.copy(x)
        # Store recent FBE values for the nonmonotone acceptance test.
        fbe_memory = []
        # Reuse objective values for the termination test.
        past = []

        # Approximate the local Lipschitz constant from two nearby gradients.
        x_ = x + np.ones_like(x)
        g = self.problem.grad_f(x)
        g_ = self.problem.grad_f(x_)
        Lf = self.problem.norm(g - g_) / np.sqrt(len(x))
        gamma = alpha / min(1e6, max(Lf, 1e-6))

        # History used to build the L-BFGS direction.
        s_hist = []
        y_hist = []
        rho_hist = []

        def lbfgs_direction(residual):
            if not s_hist:
                return -residual

            q = np.copy(residual)
            alphas = []

            for s, y, rho in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
                a = rho * self.problem.inner_prod(s, q)
                alphas.append(a)
                q = q - a * y

            yy = self.problem.inner_prod(y_hist[-1], y_hist[-1])
            if yy > 0:
                scale = self.problem.inner_prod(s_hist[-1], y_hist[-1]) / yy
            else:
                scale = 1.0

            r = scale * q

            for s, y, rho, a in zip(s_hist, y_hist, rho_hist, reversed(alphas)):
                b = rho * self.problem.inner_prod(y, r)
                r = r + s * (a - b)

            d_lbfgs = -r
            if np.isnan(d_lbfgs).any() or np.isinf(d_lbfgs).any():
                return -residual
            return d_lbfgs

        while True:

            if self.iters == 0:
                # The first PANOC+ step uses the current point as a reference.
                x_trial = np.copy(x)
                fx_trial = self.problem.f(x_trial)
                g_trial = self.problem.grad_f(x_trial)
            else:
                if self.iters == 1:
                    d = - res
                elif not momentum:
                    d = lbfgs_direction(res)
                else:
                    d = -res + beta_k * s
                       
                if np.isnan(d).any() or np.isinf(d).any():
                    d = -res
                
                tau = 1.0
                tau_backtracks = 0

                # Non-monotone threshold based on recent FBE values.
                sigma = beta * (0.5 / gamma) * (1 - alpha)
                tol_threshold = 10 * np.finfo(float).eps * (1 + abs(fbe))
                threshold = max(fbe_memory) - sigma * self.problem.inner_prod(res, res) + tol_threshold

            while True:

                self.inner_iters += 1
                if self.iters > 0:
                    x_trial = (1 - tau) * z + tau * (x + d) 
                    fx_trial = self.problem.f(x_trial)
                    g_trial = self.problem.grad_f(x_trial)

                tic = time()
                z_trial = self.problem.proj_D(x_trial - gamma * g_trial)
                self.time_proj += time() - tic
                res_trial = x_trial - z_trial
                fz_trial = self.problem.f(z_trial)

                prod = - self.problem.inner_prod(g_trial, x_trial - z_trial)
                norm2_res_trial = self.problem.inner_prod(res_trial, res_trial)

                fz_upper  = fx_trial + prod + 0.5 * alpha / gamma * norm2_res_trial
                tol_gamma = 10 * np.finfo(float).eps * (1 + abs(fz_trial))

                # Backtrack gamma when the local model is violated.
                if fz_trial > fz_upper + tol_gamma and gamma >= minimum_gamma:
                    gamma *= 0.5
                    if gamma < minimum_gamma:
                        print('stepsize `gamma` became too small ({})'.format(gamma))
                        break
                    tau = 1.0
                    tau_backtracks = 0
                    continue

                fbe_trial = fx_trial + prod + 0.5 / gamma * norm2_res_trial
        
                if self.iters == 0 or fbe_trial <= threshold or tau_backtracks >= max_backtracks:
                    break

                tau = 0.0 if tau_backtracks >= max_backtracks - 1 else tau / 2
                tau_backtracks += 1

            if gamma < minimum_gamma:
                print('Stepsize gamma became too small ({})'.format(gamma))
                self.flag = 3
                break

            if self.iters > 0:
                x_prev = np.copy(x)
                res_prev = np.copy(res) if self.iters > 0 else np.zeros_like(x)
                g_prev = np.copy(g) if self.iters > 0 else np.zeros_like(x)

            x = np.copy(x_trial)
            z = np.copy(z_trial)
            # Gradient at the projected point, needed by the stopping criterion.
            gz = self.problem.grad_f(z)
            res = np.copy(res_trial)
            g = np.copy(g_trial)
            fz = fz_trial
            fbe = fbe_trial

            if self.iters > 0:

                # Update the direction history.
                if not momentum:
                    s = x - x_prev
                    y = res - res_prev
                    sy = self.problem.inner_prod(s, y)
                    if sy > 1e-12 and np.isfinite(sy):
                        rho = 1.0 / sy
                        s_hist.append(np.copy(s))
                        y_hist.append(np.copy(y))
                        rho_hist.append(rho)
                        if len(s_hist) > memory:
                            s_hist.pop(0)
                            y_hist.pop(0)
                            rho_hist.pop(0)
                else:
                    s = x - x_prev 
                    y = g - g_prev 
                    sy = self.problem.inner_prod(s, y)
                    gnorm = self.problem.norm(g)
                    snorm = self.problem.norm(s)
                    # Build a momentum parameter from the current gradient and step information.
                    gs = self.problem.inner_prod(g, s)
                    gy = self.problem.inner_prod(g, y)
                    y2 = self.problem.norm(y)**2
                    eps = 1e-12
                    beta_k = gamma * max(0.01, -gs / (gnorm * snorm + eps)) * max(0, min(beta_max, gy / (sy + eps) - 2 * y2 / (sy + eps)**2 * gs))    
                
            fbe_memory.append(fbe)
            if len(fbe_memory) > memory:
                fbe_memory.pop(0)
            
            self.iters += 1
            if self.iters >= self.max_iters:
                print('Maximum iterations reached')
                self.flag = 2
                break

            if time() - time0 > time_limit:
                print('Time limit exceeded at iteration {}'.format(self.iters))
                self.flag = 1
                break          
 
            if self.termination(z,gz,fz,past,time0):
                self.flag = 0
                break
            
            past.append(fz)
            if len(past) > self.M:
                past.pop(0)

        return z, 0