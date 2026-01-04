#!/usr/bin/env python3
"""Q3: Multi-Factor Influence on Happiness"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Setup
PROJECT_DIR = Path(__file__).parent.parent
FIG_DIR = PROJECT_DIR / "figures"
df = pd.read_csv(PROJECT_DIR / "data" / "cleaned_data.csv")

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'axes.titleweight': 'bold'})
CONTINENT_ORDER = ['Europe', 'Oceania', 'Americas', 'Asia', 'Africa']
CONTINENT_COLORS = {
    'Europe': '#0072B2',    # blue
    'Oceania': '#009E73',   # bluish green
    'Americas': '#E69F00',  # orange
    'Asia': '#56B4E9',      # sky blue
    'Africa': '#CC79A7',    # reddish purple
}

print("Generating Q3 visualizations...")

factors = ['life_ladder', 'log_gdp_per_capita', 'social_support', 'healthy_life_expectancy',
           'freedom', 'generosity', 'corruption_perception', 'positive_affect', 'negative_affect']

# 1. Correlation Heatmap
corr = df[factors].corr()
fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0, square=True,
            linewidths=0.5, cbar_kws={'shrink': 0.8}, ax=ax, mask=mask,
            annot_kws={'size': 9})
ax.set_title('Correlation Matrix of Happiness Factors', pad=20)
plt.tight_layout()
plt.savefig(FIG_DIR / "q3_correlation_heatmap.png", dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

# 2. Pair Plot (key variables)
key_vars = ['life_ladder', 'log_gdp_per_capita', 'social_support', 'freedom', 'corruption_perception']
df_pair = df[key_vars + ['continent']].dropna()
g = sns.pairplot(df_pair, hue='continent', hue_order=CONTINENT_ORDER, palette=CONTINENT_COLORS,
                 diag_kind='kde', plot_kws={'alpha': 0.5, 's': 20}, height=2.2)
g.fig.suptitle('Pairwise Relationships by Continent', y=1.01, fontweight='bold')
plt.savefig(FIG_DIR / "q3_pair_plot.png", dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

# 3. Factor Importance: Grouped Bar by Continent
factor_cols = ['log_gdp_per_capita', 'social_support', 'healthy_life_expectancy',
               'freedom', 'generosity', 'corruption_perception', 'positive_affect', 'negative_affect']
factor_labels = ['GDP per Capita', 'Social Support', 'Life Expectancy',
                 'Freedom', 'Generosity', 'Corruption', 'Positive Affect', 'Negative Affect']

# Calculate correlations by continent
corr_by_continent = []
for continent in CONTINENT_ORDER:
    data = df[df['continent'] == continent][['life_ladder'] + factor_cols].dropna()
    if len(data) > 10:
        c = data.corr()['life_ladder'].drop('life_ladder')
        c.name = continent
        corr_by_continent.append(c)

corr_df = pd.DataFrame(corr_by_continent).T
corr_df.index = factor_labels

# Also add global correlation
global_corr = df[['life_ladder'] + factor_cols].corr()['life_ladder'].drop('life_ladder')
global_corr.index = factor_labels
corr_df['Global'] = global_corr

# Sort by global importance
corr_df = corr_df.sort_values('Global', ascending=True)

# Plot grouped horizontal bar chart
fig, ax = plt.subplots(figsize=(14, 8))
y_pos = np.arange(len(corr_df))
bar_height = 0.15
offsets = np.linspace(-2*bar_height, 2*bar_height, 5)

for i, continent in enumerate(CONTINENT_ORDER):
    ax.barh(y_pos + offsets[i], corr_df[continent], height=bar_height,
            color=CONTINENT_COLORS[continent], label=continent, alpha=0.85, edgecolor='white')

# Global line markers
for j, (idx, row) in enumerate(corr_df.iterrows()):
    ax.plot(row['Global'], j, 'k|', markersize=20, markeredgewidth=3)

ax.axvline(0, color='black', linewidth=1)
ax.set_yticks(y_pos)
ax.set_yticklabels(corr_df.index)
ax.set(xlabel='Correlation with Life Ladder',
       title='Factor Importance by Continent\n(Black markers = Global correlation)')
ax.legend(title='Continent', loc='lower right', framealpha=0.9)
ax.grid(axis='x', alpha=0.3, linestyle='--')
ax.set_xlim(-0.6, 0.9)
sns.despine()
plt.tight_layout()
plt.savefig(FIG_DIR / "q3_factor_importance.png", dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print("✓ Q3 complete: 3 figures generated")
