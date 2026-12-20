import numpy as np
from numpy.testing import assert_allclose
from statsmodels.tsa.arima.model import ARIMA
from core import simulate,metric,STEPS


def main():
    rng=np.random.default_rng(8003)
    x=rng.normal(size=500)
    r=ARIMA(x,order=(1,0,1),trend='c').fit(cov_type='none')
    y=rng.normal(size=(3,STEPS));y[1]=np.nan
    original=simulate(r,x,y,'c')
    modified=y.copy();modified[0,100:]+=20
    altered=simulate(r,x,modified,'c')
    assert_allclose(original['delay'][0],altered['delay'][0])
    # A target at t=100 may affect t>=101, not predictions at t<=100.
    assert_allclose(original['immediate'][0,:101],altered['immediate'][0,:101])
    assert not np.allclose(original['immediate'][0,101:],altered['immediate'][0,101:])
    assert np.isfinite(original['delay']).all() and np.isfinite(original['immediate']).all()
    for d in range(3):assert_allclose(original['delay'][d,0],original['immediate'][d,0])
    a=metric(np.array([1.,-2.]),np.array([2.,1.]),np.zeros(2))
    assert_allclose(1-a['wse']/a['wy2'],0)
    print('PASS delayed future-label invariance; causal immediate priors; missing whole day; equal first-step predictions; official zero baseline.')


if __name__=='__main__':main()
