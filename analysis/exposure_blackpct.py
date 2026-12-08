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
    RES, DEM_ACCESS, ANY_BLACK, SUIT, CNN_LOGIT, HOUSING_VARS, HH_CONTROLS, LOG_DIST_HWY, GEO_CONTROLS, HWY_ACCESS, PCT_RES, MBLACK_MEAN_SHARE,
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
SUIT_SWEEP = Sweep(SUIT, percentile_levels([10, 25, 50, 75, 90], where=lambda d: d['hwy'] == 1))
knot = ind_sample.loc[ind_sample['hwy'] == 1, 'logit_normalized'].quantile(0.75)

ind_sample = compute_shares(ind_sample)
### Black == proximity to Black residents
ind_sample = compute_characteristic_access(ind_sample, 'pct_black', 'dem_access', decay_m = 600, max_dist_m = 3000)
for city in ind_sample['city'].unique():
    city_mean = ind_sample.loc[ind_sample['city'] == city, 'dem_access'].mean()
    city_std = ind_sample.loc[ind_sample['city'] == city, 'dem_access'].std()
    ind_sample.loc[ind_sample['city'] == city, 'dem_access'] = (ind_sample.loc[ind_sample['city'] == city, 'dem_access'] - city_mean)/ city_std

# suitability x Black exposure based on share
CORE = interact(SUIT, DEM_ACCESS)
CONTROLS = [HOUSING_VARS, LOG_DIST_HWY, HH_CONTROLS, GEO_CONTROLS, HWY_ACCESS]

# define levels and comparison for predicted outcomes
suit_levels = {'High Suitability': ind_sample.loc[ind_sample['hwy'] == 1, 'logit_normalized'].quantile(0.75),
                 'Low Suitability': ind_sample.loc[ind_sample['hwy'] == 1, 'logit_normalized'].quantile(0.25)}
race_levels = {'Black': ind_sample['dem_access'].quantile(0.75),
                 'White': ind_sample['dem_access'].quantile(0.25),}
SUITABILITY = Comparison(effect = SUIT, effect_levels = suit_levels, across = DEM_ACCESS, across_levels = race_levels,
                         effect_name='Effect of Suitability', difference_name='Relative Effect of High Suitability on Black Neighborhoods')
RACE = Comparison(effect = DEM_ACCESS, effect_levels = race_levels, across = SUIT, across_levels = suit_levels, 
                  effect_name='Difference in Highway Placement by Race', difference_name='Relative Effect of High Suitability on Black Neighborhoods')

# spec 1 - just core variables
spec1 = Spec(CORE, CONTROLS)
fit1 = fit_logit_firth_conley(ind_sample, spec1, y_var='hwy', cutoff_m=1500)
keep = labels(CORE)
results1 = format_regression_results(fit1)

# spec 2 - add pct_res
spec1 = Spec(CORE, PCT_RES, CONTROLS)
fit1 = fit_logit_firth_conley(ind_sample, spec1, y_var='hwy', cutoff_m=1500)
keep = labels(CORE, PCT_RES)
results1 = format_regression_results(fit1)
notes = "Estimates from a Firth's bias-reduced logistic regression model of an indicator for highway construction from 1940-1959 on the covariates listed. " \
"The sample is restricted to squares that are outside the highway corridor. " \
"Highway Suitability is a logit value estimated for each square by a convolutional neural network based on geographical and geological factors. " \
"Percent Residential is a measure of the proportion of the total area of each square that is zoned for residential use. " \
"Exposure to Black Population is a location-specific weighted average of the proportion of each square's residents that are Black. " \
"Weights are computed by the exponential decay function, $\\e^(-\\tau / \\sigma)$, where $\\tau$ isthe straight-line distance between squares, " \
"$\\sigma$ is the decay parameter set to 600, and weights are set to zero beyond a distance of 3,000 meters. " \
"This measure is normalized within each city to account for city-level differences in Black population and concentration. " \
"Standard errors, reported in parenthesis, are \\textcite{conley_gmm_1999} spatial HAC standard errors with a 1,500-meter distance cutoff. " \
" *** p < 0.01, ** p < 0.05, * p < 0.1"
export_single_regression(results1, caption = "Logistic Regression: Exposure to Black Residents using Percent Black", label = 'tab:results/suitabilityxblackpct+pctres',
                         depvar = 'Highway Placement')


# simple table of predicted probabilities across suitability percentiles for Black and White areas
RACE = Comparison(effect = DEM_ACCESS, effect_levels = race_levels)
SWEEP = Sweep(SUIT, percentile_levels([25, 50, 75, 80, 85, 90, 95], where=lambda d: d['hwy'] == 1))
outcomes4 = predicted_outcomes(fit1, ind_sample, RACE, columns = SWEEP)
notes = "Average predicted probabilities of highway placement from the Firth's bias-reduced logistic regression in " \
"Table \\ref{tab:results/suitabilityxblackpct+pctres}. " \
"These probabilities are calculated by holding all covariates except for Highway Suitability and Exposure to Black Residents at their observed values. " \
"Exposure to Black Residents is calculated using the proportion of each square's population that is Black. " \
"Fourteen sets of counterfactuals are performed as follows: " \
"Black (White) areas set Exposure to Black Residents to its 75th (25th) percentile; Suitability is set to the percentile values noted in each column. " \
"Predicted probabilities are averaged across observations for each counterfactual. " \
"Standard errors are computed via the delta method from the spatial variance-covariance matrix and reported in parenthesis. " \
"P-values are only denoted for the differences reported in Panel B. *** p < 0.01, ** p < 0.05, * p < 0.1"
export_predicted_outcomes_table(outcomes4, caption = "Predicted Probabilities across Highway Suitability Percentiles: Exposure to Black Residents using Percent Black",
                                label = 'tab:predicted_outcomes/blackpct_suitabilitysweep', notes = notes, widthmultiplier = 1)