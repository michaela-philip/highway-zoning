import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.lib.data import (
    load_sample, restrict_to_discretionary, merge_cnn_probs, split_by_candidates, compute_characteristic_access, compute_shares
)
from analysis.lib.specs import (
    Spec, interact, cross, labels, leaveout_except, percentile_levels,
    RES, MBLACK_60, MBLACK_50, SUIT, MBLACK_40, HOUSING_VARS, HH_CONTROLS, LOG_DIST_HWY, GEO_CONTROLS, HWY_ACCESS, PCT_RES, MBLACK_MEAN_SHARE, MBLACK_MEAN_PCT,
)
from analysis.lib.marginal_effects import Comparison, Sweep, Strata, predicted_outcomes, export_predicted_outcomes_table
from analysis.lib.estimators import fit_logit_firth_conley
from data_code.candidates import get_candidate_dict
from helpers.latex_formatting import export_multiple_regressions, format_regression_results, export_single_regression
from analysis.lib.figures import plot_effect_curves, plot_comparison, export_figure_tex, plot_predicted_curves

cell_width = 150
df = load_sample(cell_width, impute = False)
df = merge_cnn_probs(df, f'predicted_activation-model5_{cell_width}*.csv', dataroot='cnn/')
df = df[df['zoning_change'] != 1]
df = compute_characteristic_access(df, 'hwy_40', 'hwy_access', decay_m = 500, max_dist_m = 1000)
df = compute_characteristic_access(df, 'hwy_40', 'hwy_access_wide', decay_m = 1500, max_dist_m = 3000)

df_disc = restrict_to_discretionary(df)
df_disc = compute_characteristic_access(df_disc, 'share_black', 'dem_access', decay_m = 600, max_dist_m = 3000)

candidate_dict = get_candidate_dict(cell_width)
dir_sample, ind_sample = split_by_candidates(df_disc, candidate_dict)
# SUIT_SWEEP = Sweep(SUIT, percentile_levels([10, 25, 50, 75, 90], where=lambda d: d['hwy'] == 1))
# knot = ind_sample.loc[ind_sample['hwy'] == 1, 'logit_normalized'].quantile(0.75)

ind_sample = compute_shares(ind_sample)
### Black == indicators
# ind_sample = compute_characteristic_access(ind_sample, 'pct_black', 'dem_access', decay_m = 600, max_dist_m = 3000)
# for city in ind_sample['city'].unique():
#     city_mean = ind_sample.loc[ind_sample['city'] == city, 'dem_access'].mean()
#     city_std = ind_sample.loc[ind_sample['city'] == city, 'dem_access'].std()
#     ind_sample.loc[ind_sample['city'] == city, 'dem_access'] = (ind_sample.loc[ind_sample['city'] == city, 'dem_access'] - city_mean)/ city_std

# suitability x Black exposure based on share
CORE = interact(SUIT, MBLACK_40)
CONTROLS = [HOUSING_VARS, LOG_DIST_HWY, HH_CONTROLS, GEO_CONTROLS, HWY_ACCESS]

# # define levels and comparison for predicted outcomes
# suit_levels = {'High Suitability': ind_sample.loc[ind_sample['hwy'] == 1, 'logit_normalized'].quantile(0.75),
#                  'Low Suitability': ind_sample.loc[ind_sample['hwy'] == 1, 'logit_normalized'].quantile(0.25)}
# race_levels = {'Black': ind_sample['dem_access'].quantile(0.75),
#                  'White': ind_sample['dem_access'].quantile(0.25),}
# SUITABILITY = Comparison(effect = SUIT, effect_levels = suit_levels, across = MBLACK_50, across_levels = race_levels,
#                          effect_name='Effect of Suitability', difference_name='Relative Effect of High Suitability on Black Neighborhoods')
# RACE = Comparison(effect = MBLACK_50, effect_levels = race_levels, across = SUIT, across_levels = suit_levels, 
#                   effect_name='Difference in Highway Placement by Race', difference_name='Relative Effect of High Suitability on Black Neighborhoods')

spec1 = Spec(CORE, PCT_RES, CONTROLS)
fit1 = fit_logit_firth_conley(ind_sample, spec1, y_var='hwy', cutoff_m=1500)
keep = labels(CORE, PCT_RES, HOUSING_VARS, HH_CONTROLS)
results1 = format_regression_results(fit1)
print(results1)

CORE = interact(SUIT, MBLACK_50)
fit2 = fit_logit_firth_conley(ind_sample, Spec(CORE, PCT_RES, CONTROLS), y_var='hwy', cutoff_m=1500)
results2 = format_regression_results(fit2)

CORE = interact(SUIT, MBLACK_60)
fit3 = fit_logit_firth_conley(ind_sample, Spec(CORE, PCT_RES, CONTROLS), y_var='hwy', cutoff_m=1500)
results3 = format_regression_results(fit3)

results = {'40\\% Black': results1, '50\\% Black': results2, '60\\% Black': results3}
notes = "Estimates from a Firth's bias-reduced logistic regression model of an indicator for highway construction from 1940-1959 on the covariates listed, " \
"as well as controls for geographic characteristics. The sample is restricted to squares that are outside the highway corridor. " \
"Highway Suitability is a logit value estimated for each square by a convolutional neural network based on geographical and geological factors. " \
"Percent Residential is a measure of the proportion of the total area of each square that is zoned for residential use. " \
"Majority Black is a binary variable indicating whether a square's population has a Percent Black greater than or equal to some threshold." \
"Each column contains the results of a separate regression where the threshold for Majority Black is set to the value indicated by the column name. " \
"Standard errors, reported in parenthesis, are \\textcite{conley_gmm_1999} spatial HAC standard errors with a 1,500-meter distance cutoff. " \
" *** p < 0.01, ** p < 0.05, * p < 0.1"
export_multiple_regressions(results, caption = "Logistic Regression: Highway Suitability, Majority Black status, and Percent Residential", label = 'tab:results/suitabilityxmblack405060+pctres',
                         leaveout = leaveout_except(spec1.columns, keep=keep), depvar = 'Highway Placement')

# notes = "Predicted outcomes from the Firth's bias-reduced logistic regression in Column 2 of Table \\ref{tab:results/mblack_mean_pct}, evaluated separately for Residential/Non-Residential areas and neighborhoods classified as Majority Black or White. All covariates other than Est. Highway Suitability are held constant at their own values " \
# "while predictions are reported at the 25th, 50th, 75th, and 90th percentile of the distribution of Highway Suitability values for squares containing a highway. Standard errors are computed via the delta method from the spatial covariance matrix. The Protection Effect is the difference in predicted rates between Residential and Non-Residential for both Black and White neighborhoods. . *** p < 0.01, ** p < 0.05, * p < 0.1"
RACE = Comparison(effect = MBLACK_50, effect_levels = race_levels)
SWEEP = Sweep(SUIT, percentile_levels([25, 50, 75, 80, 85, 90, 95], where=lambda d: d['hwy'] == 1))
table = predicted_outcomes(fit1, ind_sample, RACE, columns = SWEEP)

hwy_suitability_levels = ind_sample.loc[ind_sample['hwy'] == 1, 'logit_normalized']
values = np.linspace(*hwy_suitability_levels.quantile([0.01, 0.99]), 100)
plot_predicted_curves(fit1, ind_sample, effect = MBLACK_50, sweep_var = SUIT, values = values, path = 'figures/prob_curves_mblack50xsuitability')
# export_predicted_outcomes_table(table, caption = 'Predicted Highway Construction with Linear Spline', label = 'tab:predicted_outcomes/mblack_mean_pct_logitinteraction', notes = notes)

# spec1 = Spec(CORE, CNN_LOGIT, CONTROLS)
# model = fit_logit_firth_conley(ind_sample, spec1, y_var = 'hwy', cutoff_m = 1500)
# table1 = format_regression_results(model)
# notes = "Predicted outcomes from the Firth's bias-reduced logistic regression in Column 1 of Table \\ref{tab:results/mblack_mean_pct}, evaluated separately for Residential/Non-Residential areas and neighborhoods classified as Majority Black or White. All covariates other than Est. Highway Suitability are held constant at their own values " \
# "while predictions are reported at the 25th, 50th, 75th, and 90th percentile of the distribution of Highway Suitability values for squares containing a highway. Standard errors are computed via the delta method from the spatial covariance matrix. The Protection Effect is the difference in predicted rates between Residential and Non-Residential for both Black and White neighborhoods. . *** p < 0.01, ** p < 0.05, * p < 0.1"
# table = predicted_outcomes(model, ind_sample, PROTECTION, columns = SUIT_SWEEP)
# export_predicted_outcomes_table(table, caption = 'Predicted Highway Construction ', label = 'tab:predicted_outcomes/mblack_mean_pct', notes = notes)


# tables = {'(1)': table1, '(2)': table2}
# notes = "Estimates from a Firth's bias-reduced logistic regression model of an indicator for highway construction from 1940-1959 on the covariates listed, as well as controls for housing, geographic, and demographic characteristics. The sample is restricted to squares that are outside the highway corridor. Residential is a binary variable indicating whether 75\\% or more of the square is zoned for residential use. " \
# "Black is an indicator for a square having a share of the city's Black population that is greater than the city's average share. " \
# "Standard errors, reported in parenthesis, are \\textcite{conley_gmm_1999} spatial HAC standard errors with a 1,000-meter distance cutoff. Estimates in column (1) contain an uninteracted measure of highway suitability calculated by a convolutional neural network. Estimates in column (2) include the interaction between the coefficients of interest and a linear spline. *** p < 0.01, ** p < 0.05, * p < 0.1" 
# export_multiple_regressions(tables, caption = 'Effect of Majority Black status on Highway Placement', label = 'tab:results/mblack_mean_pct', leaveout = leaveout_except(spec2.columns, keep = keep), notes = notes)
