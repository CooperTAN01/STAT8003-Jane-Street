# Asset 19 candidate-model diagnostics

All ten dynamic candidates were fitted by Gaussian likelihood on the same 60-date development window (date_id 1470–1529). The grid contains 58,080 positions and 56,144 observed targets. Each model includes a constant and uses d = 0. The test period starts at date 1530 and supplies no observations to these fits.

| Model | AIC | BIC | Residual ACF at lag 20 | Ljung–Box at all four K values |
| :--- | ---: | ---: | ---: | :---: |
| AR(1) | 14610.81 | 14637.72 | −0.222 | Reject |
| AR(2) | 12009.97 | 12045.85 | −0.250 | Reject |
| MA(1) | 54593.32 | 54620.23 | −0.124 | Reject |
| ARMA(1,1) | 11847.66 | 11883.54 | −0.255 | Reject |
| ARMA(2,1) | 11848.57 | 11893.42 | −0.255 | Reject |
| ARMA(1,2) | 11848.51 | 11893.36 | −0.255 | Reject |
| MA(19) | 6862.70 | 7051.06 | −0.027 | Reject |
| MA(20) | 6759.04 | **6956.37** | −0.009 | Reject |
| MA(25) | **6747.78** | 6989.96 | −0.006 | Reject |
| MA(26) | 6749.21 | 7000.35 | −0.006 | Reject |

Ljung–Box uses the longest contiguous residual segment after initialization (45,496 residuals), with K = 30, 40, 60 and 100 and K − p − q degrees of freedom. Every candidate is rejected at each K at the 5% level. Jarque–Bera and ARCH(10) also reject residual normality and absence of ARCH effects for every candidate. A p-value printed as zero reflects numerical precision.

MA(25) has the lowest AIC, and MA(20) has the lowest BIC. Larger moving-average orders reduce the residual autocorrelation at lag 20, although the joint tests still find dependence. The frozen forecasting models were selected by rolling-origin validation. The in-sample criteria in this supplement do not change those choices.

## Supporting files

- [Model diagnostics](asset19_all_candidate_diagnostics.csv) gives the test statistics, degrees of freedom, p-values and information criteria.
- [Parameter estimates](asset19_all_candidate_parameters.csv) gives all 122 estimates, standard errors and p-values.
- [Run metadata](asset19_all_candidate_diagnostics.json) records the sample and execution settings.
- [Over-parameterization checks](overparameterization.csv) gives the original nested comparisons for the selected models, including ARMA(1,25). Filter by symbol_id 19. The standalone fits in this supplement can differ slightly from nested fits initialized from the smaller model.
- [Rolling-origin validation scores](../tune/candidate_per_asset.csv) gives the development forecast metrics.

## Reproduce

From the repository root, run the command below with the project's Python dependencies installed. Point the cache root at an experiment directory containing the development cache created by the ARIMA pipeline. Use a writable output directory for a separate run.

~~~sh
python ARIMA/src/course_asset19_diagnostics.py --cache-root /path/to/experiment --output-dir /path/to/output --workers 10
~~~
