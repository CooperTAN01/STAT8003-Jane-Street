# Candidate-model diagnostics across 39 assets

Each asset has ten dynamic candidates, fitted to its own target series over date IDs 1470–1529. The 60-date window includes a constant and uses d = 0. All tests use development data. The historical rolling-origin validation scores and the fixed test window remain those of the forecasting experiment.

The model table includes likelihood, information criteria, unit-root and stationarity tests on the target, and tests on the fitted residuals. The parameter table gives the coefficient estimates, standard errors and p-values.

- [Candidate diagnostics](all_asset_candidate_diagnostics.csv) contains one row per asset and model.
- [Parameter estimates](all_asset_candidate_parameters.csv) contains one row per fitted parameter.
- [Summary and run metadata](all_asset_candidate_summary.json) gives the coverage, test counts and result sources.
- [Asset 19 course supplement](asset19_all_candidate_diagnostics.md) gives a detailed reading of the same tests for one asset.
- [Over-parameterization comparisons](overparameterization.csv) gives the previously fitted one-term extensions for the selected models.
- [Rolling-origin validation](../tune/candidate_per_asset.csv) gives the forecasting scores used for selection.

The Ljung–Box tests use K = 30, 40, 60 and 100 and K − p − q degrees of freedom. They use the longest uninterrupted residual segment after initialization. A residual p-value printed as zero reflects numerical precision. A rejection indicates remaining dependence within the tested lags. Rolling-origin forecast errors address how well each model predicts unseen observations.

## Results

All 390 asset-model pairs have a successful fit and complete residual diagnostics. The consolidated parameter table contains 4,758 entries. The run used 14 parallel workers to fit 230 pairs, and reused 150 previously diagnosed pairs and the ten published asset 19 fits.

| Ljung–Box lag K | Pairs with no rejection at 5% |
| ---: | ---: |
| 30 | 0 |
| 40 | 2 |
| 60 | 3 |
| 100 | 0 |

Every pair was rejected for at least one K. The residual Jarque–Bera and ARCH(10) tests also rejected for all 390 pairs at the 5% level.

## Provenance and reproduction

The asset 19 course fits are included in the consolidated tables. For the other assets, existing diagnostics were reused where the model, development sample and original published test statistics matched. The remaining candidates were fitted with the same likelihood and diagnostic functions. Where available, an already fitted lower-order MA model from the same asset and window supplied starting values for optimization. The columns source and initialization identify these cases.

To reproduce from the repository root, use the package versions in the root requirements file and an experiment directory containing the prepared development cache.

~~~sh
python ARIMA/src/all_asset_candidate_diagnostics.py --cache-root /path/to/experiment --output-dir /path/to/output --workers 14
~~~

With the original run directory, add --reuse-selected to reuse the saved, matching fitted-model diagnostics. The script saves each completed new fit under the output directory's tasks folder and picks it up on a rerun. Starting values can cause small numerical differences between standalone and nested fits.
