#!/usr/bin/env python3
"""Q4: Regional and Development Level Comparison"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Setup
PROJECT_DIR = Path(__file__).parent.parent
FIG_DIR = PROJECT_DIR / "figures"
df = pd.read_csv(PROJECT_DIR / "data" / "cleaned_data.csv")

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial'], 'axes.titleweight': 'bold'})
CONTINENT_ORDER = ['Europe', 'Oceania', 'Americas', 'Asia', 'Africa']
CONTINENT_COLORS = {
    'Europe': '#0072B2',    # blue
    'Oceania': '#009E73',   # bluish green
    'Americas': '#E69F00',  # orange
    'Asia': '#56B4E9',      # sky blue
    'Africa': '#CC79A7',    # reddish purple
}

print("Generating Q4 visualizations...")

# 1. Continent Violin Plot
fig, ax = plt.subplots(figsize=(12, 7))
order = df.groupby('continent')['life_ladder'].median().sort_values(ascending=False).index
sns.violinplot(data=df, x='continent', y='life_ladder', order=order,
               palette=CONTINENT_COLORS, ax=ax)
ax.set(xlabel='Continent', ylabel='Life Ladder Score',
       title='Happiness Distribution by Continent')
sns.despine()
plt.tight_layout()
plt.savefig(FIG_DIR / "q4_continent_violin.png", dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

# 2. Temporal Trends by Continent
trends = df.groupby(['year', 'continent'])['life_ladder'].mean().reset_index()
fig, ax = plt.subplots(figsize=(14, 6))
for continent in CONTINENT_ORDER:
    if continent not in trends['continent'].values:
        continue
    data = trends[trends['continent'] == continent]
    ax.plot(data['year'], data['life_ladder'], marker='o', linewidth=2.5, markersize=6,
            label=continent, color=CONTINENT_COLORS.get(continent, '#666'))
ax.set(xlabel='Year', ylabel='Average Life Ladder Score',
       title='Continental Happiness Trends (2005-2020)')
ax.legend(ncol=2)
ax.grid(alpha=0.3, linestyle='--')
sns.despine()
plt.tight_layout()
plt.savefig(FIG_DIR / "q4_continent_trends.png", dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

# 3. Bubble Chart (GDP vs Social Support, sized by Happiness)
df_2020 = df[df['year'] == 2020].dropna(subset=['log_gdp_per_capita', 'social_support', 'life_ladder'])
fig, ax = plt.subplots(figsize=(12, 8))
for continent in CONTINENT_ORDER:
    data = df_2020[df_2020['continent'] == continent]
    if data.empty:
        continue
    ax.scatter(data['log_gdp_per_capita'], data['social_support'],
               s=data['life_ladder'] * 100, alpha=0.6, label=continent,
               color=CONTINENT_COLORS.get(continent, '#666'), edgecolors='black', linewidth=0.5)

# Annotate notable countries
notable = df_2020.nlargest(3, 'life_ladder')
for _, row in notable.iterrows():
    ax.annotate(row['country'], (row['log_gdp_per_capita'], row['social_support']),
                xytext=(5, 5), textcoords='offset points', fontsize=8,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.5))

ax.set(xlabel='Log GDP per Capita', ylabel='Social Support',
       title='Economic Development, Social Support, and Happiness (2020)\n(Bubble size = Happiness score)')
ax.legend(title='Continent', loc='lower right')
ax.grid(alpha=0.3, linestyle='--')
sns.despine()
plt.tight_layout()
plt.savefig(FIG_DIR / "q4_bubble_chart.png", dpi=300, bbox_inches='tight', facecolor='white')
plt.close()

print("✓ Q4 complete: 3 figures generated")
