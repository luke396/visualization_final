#!/usr/bin/env python3
"""Q2: Economic Development and Happiness Relationship"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import linregress

# Setup
PROJECT_DIR = Path(__file__).parent.parent
FIG_DIR = PROJECT_DIR / "figures"
df = pd.read_csv(PROJECT_DIR / "data" / "cleaned_data.csv")
df_clean = df.dropna(subset=['log_gdp_per_capita', 'life_ladder'])

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'], 'axes.titleweight': 'bold'})
CONTINENT_ORDER = ['Europe', 'Oceania', 'Americas', 'Asia', 'Africa']
CONTINENT_COLORS = {
    'Europe': '#0072B2',    # blue
    'Oceania': '#009E73',   # bluish green
    'Americas': '#E69F00',  # orange
    'Asia': '#56B4E9',      # sky blue
    'Africa': '#CC79A7',    # reddish purple
}

print("Generating Q2 visualizations...")

# 1. Scatter Plot with Per-Continent Regression Lines + CI Bands
fig, ax = plt.subplots(figsize=(12, 8))

# Scatter points by continent
for continent in CONTINENT_ORDER:
    data = df_clean[df_clean['continent'] == continent]
    ax.scatter(data['log_gdp_per_capita'], data['life_ladder'],
               alpha=0.4, s=30, label=continent, color=CONTINENT_COLORS[continent])

# Per-continent regression with CI bands
x_range = np.linspace(df_clean['log_gdp_per_capita'].min(), df_clean['log_gdp_per_capita'].max(), 100)
for continent in CONTINENT_ORDER:
    data = df_clean[df_clean['continent'] == continent]
    if len(data) < 10:
        continue
    x, y = data['log_gdp_per_capita'].values, data['life_ladder'].values
    slope, intercept, r, _, se = linregress(x, y)
    y_pred = slope * x_range + intercept

    # Confidence interval (approximate)
    n = len(x)
    se_fit = se * np.sqrt(1/n + (x_range - x.mean())**2 / ((x - x.mean())**2).sum())
    ci = 1.96 * se_fit

    ax.plot(x_range, y_pred, color=CONTINENT_COLORS[continent], linewidth=2, alpha=0.8)
    ax.fill_between(x_range, y_pred - ci, y_pred + ci,
                    color=CONTINENT_COLORS[continent], alpha=0.1)

# Global regression (dashed)
slope, intercept, r, _, _ = linregress(df_clean['log_gdp_per_capita'], df_clean['life_ladder'])
ax.plot(x_range, slope * x_range + intercept, 'k--', linewidth=2.5,
        label=f'Global (R={r:.2f})', alpha=0.7)

ax.set(xlabel='Log GDP per Capita', ylabel='Life Ladder Score',
       title='GDP vs Happiness: Continent-Specific Relationships\n(Shaded areas = 95% CI)')
ax.legend(loc='lower right', framealpha=0.9, ncol=2)
ax.grid(alpha=0.3, linestyle='--')
sns.despine()
plt.tight_layout()
plt.savefig(FIG_DIR / "q2_gdp_vs_happiness.png", dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

# 2. Income Groups: Violin + Strip Plot
fig, ax = plt.subplots(figsize=(12, 8))
order = ['Low income', 'Lower-middle income', 'Upper-middle income', 'High income']
df_income = df_clean.dropna(subset=['gdp_category'])

# Violin plot
sns.violinplot(data=df_income, x='gdp_category', y='life_ladder', order=order,
               palette='viridis', ax=ax, inner=None, alpha=0.6)

# Strip plot overlay colored by continent
sns.stripplot(data=df_income, x='gdp_category', y='life_ladder', order=order,
              hue='continent', hue_order=CONTINENT_ORDER, palette=CONTINENT_COLORS,
              ax=ax, size=5, alpha=0.7, dodge=False, jitter=0.25)

# Quartile reference lines
for q, style in [(0.25, ':'), (0.5, '--'), (0.75, ':')]:
    val = df_income['life_ladder'].quantile(q)
    ax.axhline(val, color='gray', linestyle=style, linewidth=1, alpha=0.5)

ax.set(xlabel='Income Group', ylabel='Life Ladder Score',
       title='Happiness by Income Level\n(Points colored by continent)')
ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha='right')
ax.legend(title='Continent', loc='upper left', framealpha=0.9)
sns.despine()
plt.tight_layout()
plt.savefig(FIG_DIR / "q2_income_groups.png", dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

# 3. Marginal Effect with CI Band and Annotated Zones
bins = pd.qcut(df_clean['log_gdp_per_capita'], q=10, duplicates='drop')
marginal = df_clean.groupby(bins).agg({
    'log_gdp_per_capita': ['mean', 'count'],
    'life_ladder': ['mean', 'std']
}).reset_index(drop=True)
marginal.columns = ['gdp_mean', 'n', 'happiness_mean', 'happiness_std']

# Calculate marginal effect and SE
marginal['marginal_effect'] = marginal['happiness_mean'].diff() / marginal['gdp_mean'].diff()
marginal['se'] = marginal['happiness_std'] / np.sqrt(marginal['n'])
marginal['effect_se'] = marginal['se'].rolling(2).mean() * 2  # Approximate

fig, ax = plt.subplots(figsize=(12, 7))

# Shaded zones (colorblind-safe palette)
ax.axhspan(0.8, 2, alpha=0.18, color='#56B4E9', label='High returns zone')
ax.axhspan(0, 0.8, alpha=0.18, color='#F0E442', label='Diminishing returns zone')
ax.axhspan(-0.5, 0, alpha=0.18, color='#999999', label='Negative returns zone')

# Main line with CI
x = marginal['gdp_mean'][1:].values
y = marginal['marginal_effect'][1:].values
se = marginal['effect_se'][1:].fillna(0.1).values

ax.plot(x, y, marker='o', linewidth=2.5, markersize=10, color='#2c3e50', zorder=5)
ax.fill_between(x, y - 1.96*se, y + 1.96*se, color='#2c3e50', alpha=0.2)

ax.axhline(0, color='black', linewidth=1)

# Annotations
ax.annotate('High marginal returns\n(poverty → development)',
            xy=(7.5, 1.2), fontsize=10, ha='center', style='italic')
ax.annotate('Diminishing returns\n(middle income)',
            xy=(9.5, 0.5), fontsize=10, ha='center', style='italic')
ax.annotate('Wealth saturation\n(rich countries)',
            xy=(11, 0.2), fontsize=10, ha='center', style='italic')

ax.set(xlabel='Log GDP per Capita', ylabel='Marginal Effect on Happiness',
       title='Diminishing Returns: How GDP Growth Affects Happiness\n(Shaded band = 95% CI)')
ax.set_ylim(-0.5, 2)
ax.legend(loc='upper right', framealpha=0.9)
ax.grid(alpha=0.3, linestyle='--')
sns.despine()
plt.tight_layout()
plt.savefig(FIG_DIR / "q2_marginal_effect.png", dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print("✓ Q2 complete: 3 figures generated")
