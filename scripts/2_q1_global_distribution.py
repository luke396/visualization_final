#!/usr/bin/env python3
"""Q1: Global Happiness Distribution and Temporal Evolution"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import geopandas as gpd
from pathlib import Path

# Setup
PROJECT_DIR = Path(__file__).parent.parent
DATA_FILE = PROJECT_DIR / "data" / "cleaned_data.csv"
FIG_DIR = PROJECT_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 11,
    'axes.titleweight': 'bold',
})

CONTINENT_ORDER = ['Europe', 'Oceania', 'Americas', 'Asia', 'Africa']
CONTINENT_COLORS = {
    'Europe': '#0072B2',    # blue
    'Oceania': '#009E73',   # bluish green
    'Americas': '#E69F00',  # orange
    'Asia': '#56B4E9',      # sky blue
    'Africa': '#CC79A7',    # reddish purple
}
IMPROVED_COLOR = '#0072B2'
DECLINED_COLOR = '#D55E00'

df = pd.read_csv(DATA_FILE)
df_2020 = df[df['year'] == 2020].dropna(subset=['life_ladder']).copy()

print("Generating Q1 visualizations...")

# 1. World Map (prefer zip to avoid missing shapefile sidecar files)
ne_zip = PROJECT_DIR / "data" / "ne_110m_admin_0_countries.zip"
ne_shp = PROJECT_DIR / "data" / "naturalearth_lowres.shp"
if ne_zip.exists():
    world = gpd.read_file(f"zip://{ne_zip.resolve().as_posix()}")
elif ne_shp.exists():
    world = gpd.read_file(ne_shp)
    country_map = {
        'Czech Republic': 'Czechia',
        'Serbia': 'Republic of Serbia',
        'Taiwan Province of China': 'Taiwan',
        'Tanzania': 'United Republic of Tanzania',
        'United States': 'United States of America',
    }
    df_2020['country_map'] = df_2020['country'].replace(country_map)
    world_data = world.merge(df_2020, left_on='ADMIN', right_on='country_map', how='left')

    fig, ax = plt.subplots(figsize=(16, 10))
    world_data.plot(column='life_ladder', cmap='viridis', linewidth=0.5, ax=ax,
                    edgecolor='0.8', legend=True, missing_kwds={'color': 'lightgrey'},
                    legend_kwds={'label': 'Happiness Score', 'shrink': 0.6})
    ax.set_title('World Happiness Index 2020', fontsize=20, fontweight='bold', pad=20)
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(FIG_DIR / "q1_world_happiness_map_2020.png", dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
else:
    print(f"! Skipping map: Natural Earth data not found at {ne_zip} or {ne_shp}")

# 2. Distribution: Overlaid KDE by Continent with Rug Plot
dist_data = df['life_ladder'].dropna()
mean, median = dist_data.mean(), dist_data.median()
fig, ax = plt.subplots(figsize=(12, 7))
for continent in CONTINENT_ORDER:
    data = df[df['continent'] == continent]['life_ladder'].dropna()
    color = CONTINENT_COLORS[continent]
    sns.kdeplot(data, ax=ax, color=color, fill=True, alpha=0.35, linewidth=2, label=continent)
    # Rug plot at bottom
    ax.plot(data, np.zeros_like(data) - 0.02 * (CONTINENT_ORDER.index(continent) + 1),
            '|', color=color, alpha=0.5, markersize=4)

ax.axvline(mean, color='#333', linestyle='--', linewidth=2, label=f'Global Mean: {mean:.2f}')
ax.axvline(median, color='#333', linestyle=':', linewidth=2, label=f'Global Median: {median:.2f}')
ax.set(xlabel='Life Ladder Score', ylabel='Density',
       title='Happiness Distribution by Continent (2005-2020)')
ax.legend(loc='upper left', framealpha=0.9)
ax.set_ylim(bottom=-0.15)
sns.despine()
plt.tight_layout()
plt.savefig(FIG_DIR / "q1_happiness_distribution.png", dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

# 2b. Distribution: Histogram + Box Plot
fig = plt.figure(figsize=(12, 6))
gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.05)
ax_hist = fig.add_subplot(gs[0])
ax_box = fig.add_subplot(gs[1], sharex=ax_hist)

ax_hist.hist(dist_data, bins=30, color='#0072B2', edgecolor='white', alpha=0.85)
ax_hist.axvline(mean, color='#333', linestyle='--', linewidth=2, label=f'Mean: {mean:.2f}')
ax_hist.axvline(median, color='#333', linestyle=':', linewidth=2, label=f'Median: {median:.2f}')
ax_hist.set(ylabel='Count', title='Overall Happiness Distribution (2005-2020)')
ax_hist.legend(loc='upper right', framealpha=0.9)
ax_hist.grid(axis='y', alpha=0.2, linestyle='--')

ax_box.boxplot(
    dist_data, vert=False, patch_artist=True,
    boxprops=dict(facecolor='#56B4E9', alpha=0.6, edgecolor='#333'),
    medianprops=dict(color='#333', linewidth=2),
    whiskerprops=dict(color='#333'),
    capprops=dict(color='#333'),
    flierprops=dict(marker='o', markersize=3, markerfacecolor='#999999',
                    markeredgecolor='#999999', alpha=0.6)
)
ax_box.set(xlabel='Life Ladder Score', yticks=[])
sns.despine(ax=ax_hist)
sns.despine(ax=ax_box, left=True)
plt.tight_layout()
plt.savefig(FIG_DIR / "q1_happiness_hist_box.png", dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

# 3. Temporal Trends with Confidence Intervals
trends = df.groupby(['year', 'continent'])['life_ladder'].agg(['mean', 'sem']).reset_index()
fig, ax = plt.subplots(figsize=(14, 6))
for continent in CONTINENT_ORDER:
    data = trends[trends['continent'] == continent]
    color = CONTINENT_COLORS[continent]
    ax.plot(data['year'], data['mean'], marker='o', linewidth=2.5, label=continent, color=color)
    ax.fill_between(data['year'],
                    data['mean'] - 1.96 * data['sem'],
                    data['mean'] + 1.96 * data['sem'],
                    color=color, alpha=0.15)
ax.set(xlabel='Year', ylabel='Average Life Ladder Score',
       title='Happiness Trends by Continent (2005-2020)', ylim=(3.5, 7.5))
ax.legend(ncol=2, loc='upper left')
ax.grid(alpha=0.3, linestyle='--')
sns.despine()
plt.tight_layout()
plt.savefig(FIG_DIR / "q1_happiness_trends_by_continent.png", dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

# 4. Dumbbell Chart: 2015 vs 2020 Change
df_2015 = df[df['year'] == 2015].dropna(subset=['life_ladder', 'log_gdp_per_capita'])
df_2020_full = df[df['year'] == 2020].dropna(subset=['life_ladder', 'log_gdp_per_capita'])

# Merge to get countries with both years
compare = df_2015[['country', 'life_ladder', 'log_gdp_per_capita']].merge(
    df_2020_full[['country', 'life_ladder', 'log_gdp_per_capita', 'continent']],
    on='country', suffixes=('_2015', '_2020'))
compare['change'] = compare['life_ladder_2020'] - compare['life_ladder_2015']

# Select top 8 improved and bottom 8 declined
top_improved = compare.nlargest(8, 'change')
top_declined = compare.nsmallest(8, 'change')
dumbbell_data = pd.concat([top_improved, top_declined]).sort_values('change', ascending=True)

fig, ax = plt.subplots(figsize=(12, 10))
y_pos = np.arange(len(dumbbell_data))

for i, (_, row) in enumerate(dumbbell_data.iterrows()):
    color = IMPROVED_COLOR if row['change'] > 0 else DECLINED_COLOR
    # Connecting line
    ax.plot([row['life_ladder_2015'], row['life_ladder_2020']], [i, i],
            color=color, linewidth=2, alpha=0.7)
    # 2015 point (hollow)
    ax.scatter(row['life_ladder_2015'], i, s=80, facecolors='white',
               edgecolors='#666', linewidth=1.5, zorder=3)
    # 2020 point (filled, size by GDP)
    size = (row['log_gdp_per_capita_2020'] - 6) * 40 + 60
    ax.scatter(row['life_ladder_2020'], i, s=size, color=color,
               edgecolors='black', linewidth=0.5, zorder=4)

ax.set_yticks(y_pos)
ax.set_yticklabels(dumbbell_data['country'])
ax.axhline(7.5, color='black', linestyle='--', linewidth=1, alpha=0.5)
ax.text(2.8, 7.5, '← Declined | Improved →', ha='center', va='bottom', fontsize=10, style='italic')

# Legend
ax.scatter([], [], s=80, facecolors='white', edgecolors='#666', linewidth=1.5, label='2015')
ax.scatter([], [], s=100, color=IMPROVED_COLOR, edgecolors='black', linewidth=0.5, label='2020 (improved)')
ax.scatter([], [], s=100, color=DECLINED_COLOR, edgecolors='black', linewidth=0.5, label='2020 (declined)')
ax.legend(loc='lower right', framealpha=0.9)

ax.set(xlabel='Life Ladder Score', title='Happiness Change: 2015 → 2020\n(Point size = GDP per capita)')
ax.set_xlim(2.5, 8)
ax.grid(axis='x', alpha=0.3, linestyle='--')
sns.despine()
plt.tight_layout()
plt.savefig(FIG_DIR / "q1_top_bottom_countries.png", dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print("✓ Q1 complete: 5 figures generated")
