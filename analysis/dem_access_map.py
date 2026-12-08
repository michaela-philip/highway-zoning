import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.lib.data import load_sample, compute_characteristic_access, compute_shares, merge_cnn_probs
from analysis.lib.figures import plot_access_map, export_figure_tex, plot_access_maps_side_by_side

CITY = 'atlanta'

# dem_access built the same way as in exposure_blackshare.py, but over the whole sample
# (not just the indirect sample), then standardized within each city
cell_width = 150
df = load_sample(cell_width, impute = False)
city_grid = df[df['city'] == CITY]  # every square in the city, for the gray background
df = df[df['zoning_change'] != 1]
df = merge_cnn_probs(df, f'predicted_activation-model5_{cell_width}*.csv', dataroot='cnn/')

df = compute_shares(df)
df = compute_characteristic_access(df, 'share_black', 'dem_access', decay_m = 600, max_dist_m = 3000)
for city in df['city'].unique():
    city_mean = df.loc[df['city'] == city, 'dem_access'].mean()
    city_std = df.loc[df['city'] == city, 'dem_access'].std()
    df.loc[df['city'] == city, 'dem_access'] = (df.loc[df['city'] == city, 'dem_access'] - city_mean)/ city_std

plot_access_map(df[df['city'] == CITY], city_grid, 'dem_access',
                path = f'figures/dem_access_{CITY}.pdf',
                colorbar_label = 'Exposure to Black Population (standardized)',
                excluded_label = 'Dropped (zoning change)',
                hwy_40 = False, hwy = False)

notes = "Each square is a 150m grid cell in Atlanta, shaded by its distance-decayed access to the city's Black population " \
"(600m decay, 3km cutoff), standardized to mean zero and unit standard deviation within the city. The color scale is truncated " \
"at the 1st and 99th percentiles. Squares containing a highway built before 1940 are shown in dark gray; squares dropped from " \
"the sample because their zoning changed are shown in light gray."
export_figure_tex(f'figures/dem_access_{CITY}.pdf', caption = 'Exposure to Black Population, Atlanta',
                  label = f'fig:dem_access_{CITY}', notes = notes)

plot_access_map(df[df['city'] == CITY], city_grid, 'pct_black',
                path = f'figures/pct_black_{CITY}.pdf',
                colorbar_label = 'Percent Black Population',
                excluded_label = 'Dropped (zoning change)',
                clip_quantiles = None,
                hwy_40 = False, hwy = False)

plot_access_map(df[df['city'] == CITY], city_grid, 'share_black',
                path = f'figures/share_black_{CITY}.pdf',
                colorbar_label = 'Share of Black Residents',
                excluded_label = 'Dropped (zoning change)',
                hwy_40 = False, hwy = False,
                nonlinearcmap = 'power')

plot_access_maps_side_by_side(
    df[df['city'] == CITY], city_grid,
    left  = dict(value_col='dem_access', title='(a) Exposure to Black Population',
                 colorbar_label='Exposure (standardized)'),
    right = dict(value_col='pct_black', title='(b) Percent Black',
                 colorbar_label='Percent Black Population', nonlinearcmap = 'power'),
    path = f'figures/dem_access_pct_black_{CITY}.pdf',
    excluded_label = 'Dropped (zoning change)',
    hwy_40 = False, hwy = False,
)

plot_access_maps_side_by_side(
    df[df['city'] == CITY], city_grid,
    left  = dict(value_col='dem_access', title='(a) Exposure to Black Population',
                 colorbar_label='Exposure (standardized)'),
    right = dict(value_col='share_black', title='(b) Share Black',
                 colorbar_label='Share of Black Population', nonlinearcmap = 'power'),
    path = f'figures/dem_access_share_black_{CITY}.pdf',
    excluded_label = 'Dropped (zoning change)',
    hwy_40 = False, hwy = False,
)

notes = ("Each square is a 150m grid cell in Atlanta. Panel (a) shades squares by distance-decayed exposure to the "
         "city's Black population (600m decay, 3km cutoff), standardized to mean zero and unit standard deviation "
         "within the city. Panel (b) shades squares by the percent of residents who are Black. The color scale in panel (a) "
         "is truncated at the 1st and 99th percentile. The two scales differ. "
         "Squares dropped from the sample because their zoning changed are shown in light gray.")
export_figure_tex(f'figures/dem_access_pct_black_{CITY}.pdf',
                  caption = 'Exposure to Black Population and Percent Black, Atlanta',
                  label = f'fig:dem_access_pct_black_{CITY}', notes = notes)

notes = ("Each square is a 150m grid cell in Atlanta. Panel (a) shades squares by distance-decayed exposure to the "
         "city's Black population (600m decay, 3km cutoff), standardized to mean zero and unit standard deviation "
         "within the city. Panel (b) shades squares by the share of the city's Black population residing in them. The color scale in panel (a) "
         "is truncated at the 1st and 99th percentile. The two scales differ. "
         "Squares dropped from the sample because their zoning changed are shown in light gray.")
export_figure_tex(f'figures/dem_access_share_black_{CITY}.pdf',
                  caption = 'Exposure to Black Population and Share of Black Population, Atlanta',
                  label = f'fig:dem_access_share_black_{CITY}', notes = notes)


import matplotlib.pyplot as plt
bins = np.linspace(df['logit_normalized'].min(), df['logit_normalized'].max(), 40)
fig, ax = plt.subplots()
ax.hist(df.loc[df['hwy'] == 0, 'logit_normalized'], bins=bins, density=True, alpha=0.6, label='No Highway')
ax.hist(df.loc[df['hwy'] == 1, 'logit_normalized'], bins=bins, density=True, alpha=0.6, label='Highway')
ax.set_xlabel('Logit Normalized')
ax.set_ylabel('Density')
ax.legend()
plt.savefig(f'figures/logit_normalized.pdf', bbox_inches='tight', dpi=300)
notes = "Distribution of Logit Normalized Values for Squares with and without Highways. " 
export_figure_tex(f'figures/logit_normalized.pdf', caption = 'Distribution of Logit Normalized Values',
                  label = f'fig:logit_normalized', notes = notes)    