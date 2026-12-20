"""Exact Gaussian likelihood for high-order stationary ARMA models.

Pure MA observations separated by at least q missing grid positions are
independent blocks, so their exact marginal likelihoods can be summed.
"""
import hashlib
import time
import warnings
import numpy as np
from scipy.optimize import minimize
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.innovations.arma_innovations import arma_innovations

_warm = {}


def seed_high_order(y, order, trend, record):
    if record.get('status') != 'ok':
        return
    p,q=order
    params=record['params']
    values=([params.get('const',float(np.nanmean(y)))] if trend=='c' else [])
    values += [params[f'ar.L{i}'] for i in range(1,p+1)]
    values += [params[f'ma.L{i}'] for i in range(1,q+1)]
    values += [params['sigma2']]
    signature=(hashlib.blake2b(np.asarray(y,dtype=float).tobytes(),digest_size=12).hexdigest(),trend)
    _warm[(signature,p,q)]=np.asarray(values)


def fit_high_order(y, order, trend, cov=False):
    begin = time.time()
    y = np.asarray(y, dtype=float)
    p, q = order
    good = np.isfinite(y)
    edges = np.diff(np.r_[False, good, False].astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    blocks = [y[a:b] for a, b in zip(starts, ends)]
    n = int(good.sum())
    rec = dict(p=p, d=0, q=q, trend=trend, observed_n=n, grid_n=len(y),
               missing_n=int((~good).sum()), attempts=[], warnings=[])
    if n < 500:
        return None, {**rec, 'status':'fallback', 'reason':'insufficient_history', 'seconds':time.time()-begin}
    gaps = starts[1:] - ends[:-1]
    block_likelihood = not p and np.all(gaps >= q)
    use_innovations = len(blocks) == 1 or block_likelihood
    scale = max(float(np.std(y[good])), 1e-6)
    standardized = y / scale
    standardized_blocks = [b / scale for b in blocks]
    model = ARIMA(standardized, order=(p, 0, q), trend=trend,
                  enforce_stationarity=True, enforce_invertibility=True)
    has_mean = trend == 'c'
    initial = np.r_[([float(np.mean(standardized[good]))] if has_mean else []),
                    np.zeros(p+q), 1.]
    signature = (hashlib.blake2b(y.tobytes(), digest_size=12).hexdigest(), trend)
    # Start a nested extension at the fitted smaller model, retaining the
    # ability to achieve its likelihood by setting the added coefficient to 0.
    for (key, wp, wq), values in reversed(list(_warm.items())):
        if key == signature and wp <= p and wq <= q:
            start = int(has_mean)
            if has_mean:
                initial[0] = values[0] / scale
            initial[start:start+wp] = values[start:start+wp]
            initial[start+p:start+p+wq] = values[start+wp:start+wp+wq]
            break
    x0 = model.untransform_params(initial)[:-1]
    concentrated = None
    if not use_innovations:
        concentrated = ARIMA(standardized, order=(p,0,q), trend=trend,
            enforce_stationarity=True, enforce_invertibility=True, concentrate_scale=True)

    def profile(x, return_variance=False):
        pars = model.transform_params(np.r_[x, 1.])
        mu = pars[0] if has_mean else 0.
        start = int(has_mean)
        ar = pars[start:start+p]
        ma = pars[start+p:-1]
        if use_innovations:
            squared, log_variance = 0., 0.
            for block in standardized_blocks:
                errors, variance = arma_innovations(block-mu, ar_params=ar, ma_params=ma, sigma2=1.)
                squared += float(np.sum(errors**2/variance))
                log_variance += float(np.sum(np.log(variance)))
            variance = max(squared/n, 1e-14)
            loss = .5*(np.log(2*np.pi)+1+np.log(variance)+log_variance/n)
        else:
            # Missing observations in ARMA require their Kalman likelihood.
            likelihood = concentrated.loglike(pars[:-1])
            if return_variance:
                filtered = concentrated.filter(pars[:-1], cov_type='none', low_memory=True)
                return float(filtered.scale)
            loss = -float(likelihood)/n
        return variance if return_variance else loss

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            opt = minimize(profile, x0, method='L-BFGS-B', options={
                'maxiter':200, 'ftol':1e-11, 'gtol':1e-6, 'maxls':30})
            rec['attempts'].append({'method':'profile_exact_Gaussian_LBFGS',
                'converged':bool(opt.success), 'iterations':int(opt.nit),
                'message':str(opt.message), 'gradient_max_abs':float(np.max(np.abs(opt.jac)))})
            if not opt.success:
                opt = minimize(profile, opt.x, method='L-BFGS-B', options={
                    'maxiter':400, 'ftol':1e-12, 'gtol':3e-6, 'maxls':50})
                rec['attempts'].append({'method':'profile_LBFGS_retry',
                    'converged':bool(opt.success), 'iterations':int(opt.nit), 'message':str(opt.message)})
            if not opt.success or not np.isfinite(opt.fun):
                raise RuntimeError('high_order_optimization_not_converged')
            pars = model.transform_params(np.r_[opt.x,1.])
            pars[-1] = profile(opt.x, True)*scale**2
            if has_mean:
                pars[0] *= scale
            original = ARIMA(y, order=(p,0,q), trend=trend,
                enforce_stationarity=True, enforce_invertibility=True)
            if cov:
                # Keep residuals and their variances, but only terminal state
                # arrays. Forecasts and daily continuation use filter_results.
                memory = 4+8+16+32+128+256
                result = original.filter(pars, cov_type='opg', conserve_memory=memory)
            else:
                result = original.filter(pars, cov_type='none', low_memory=True)
            expected = -float(opt.fun)*n-n*np.log(scale)
            if not np.isclose(result.llf, expected, rtol=1e-7, atol=1e-4):
                raise RuntimeError(f'likelihood_mismatch:{result.llf}:{expected}')
            rec.update(status='ok', reason='', params=dict(zip(result.param_names,map(float,pars))),
                aic=float(result.aic), aicc=float(result.aicc), bic=float(result.bic), llf=float(result.llf),
                min_AR_root=float(np.min(abs(result.arroots))) if p else None,
                min_MA_root=float(np.min(abs(result.maroots))) if q else None,
                estimation='profile exact Gaussian likelihood; finite-block MA / innovations / Kalman',
                independent_observed_blocks=len(blocks) if block_likelihood else None,
                profiled_likelihood_verified=True)
            if cov:
                rec['parameter_inference']=[dict(parameter=name,estimate=float(pars[i]),
                    standard_error=float(result.bse[i]),pvalue=float(result.pvalues[i]))
                    for i,name in enumerate(result.param_names)]
            rec['warnings']=sorted(set(str(w.message) for w in caught))
            _warm[(signature,p,q)]=pars.copy()
            while len(_warm)>24:
                _warm.pop(next(iter(_warm)))
    except Exception as exc:
        result=None
        rec.update(status='fallback',reason=type(exc).__name__+': '+str(exc))
    rec['seconds']=time.time()-begin
    return result, rec


def continue_state(state, values):
    model = state.model.clone(values)
    model.ssm.initialize_known(state.filter_results.predicted_state[:,-1],
                               state.filter_results.predicted_state_cov[:,:,-1])
    return model.filter(state.params, cov_type='none')


def forecast_standard_deviation(state, steps):
    """Retain all future innovation covariances after low-memory fitting."""
    prediction_model = state.model.clone(np.full(steps, np.nan))
    prediction_model.ssm.initialize_known(
        state.filter_results.predicted_state[:, -1],
        state.filter_results.predicted_state_cov[:, :, -1])
    prediction = prediction_model.filter(state.params, cov_type='none')
    variance = prediction.filter_results.forecasts_error_cov[0, 0]
    if not np.isfinite(variance).all():
        raise RuntimeError('Nonfinite forecast variance after explicit propagation')
    return np.sqrt(np.maximum(variance, 1e-12))
