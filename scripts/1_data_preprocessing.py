#!/usr/bin/env python3
"""
Data Preprocessing Script
World Happiness Report Data Cleaning and Feature Engineering
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Constants
DATA_DIR = Path(__file__).parent.parent / "data"
INPUT_FILE = DATA_DIR / "world-happiness-report.csv"
OUTPUT_FILE = DATA_DIR / "cleaned_data.csv"

# Country to continent mapping (based on UN M49 regions)
COUNTRY_TO_CONTINENT = {
    # Europe
    'Albania': 'Europe', 'Austria': 'Europe', 'Belgium': 'Europe', 'Bulgaria': 'Europe',
    'Croatia': 'Europe', 'Cyprus': 'Europe', 'Czech Republic': 'Europe', 'Czechia': 'Europe',
    'Denmark': 'Europe', 'Estonia': 'Europe', 'Finland': 'Europe', 'France': 'Europe',
    'Germany': 'Europe', 'Greece': 'Europe', 'Hungary': 'Europe', 'Iceland': 'Europe',
    'Ireland': 'Europe', 'Italy': 'Europe', 'Kosovo': 'Europe', 'Latvia': 'Europe',
    'Lithuania': 'Europe', 'Luxembourg': 'Europe', 'Malta': 'Europe', 'Moldova': 'Europe',
    'Montenegro': 'Europe', 'Netherlands': 'Europe', 'North Macedonia': 'Europe',
    'Norway': 'Europe', 'Poland': 'Europe', 'Portugal': 'Europe', 'Romania': 'Europe',
    'Russia': 'Europe', 'Serbia': 'Europe', 'Slovakia': 'Europe', 'Slovenia': 'Europe',
    'Spain': 'Europe', 'Sweden': 'Europe', 'Switzerland': 'Europe', 'Ukraine': 'Europe',
    'United Kingdom': 'Europe', 'Bosnia and Herzegovina': 'Europe', 'North Cyprus': 'Europe',
    'Belarus': 'Europe',

    # Asia
    'Afghanistan': 'Asia', 'Armenia': 'Asia', 'Azerbaijan': 'Asia', 'Bahrain': 'Asia',
    'Bangladesh': 'Asia', 'Bhutan': 'Asia', 'Cambodia': 'Asia', 'China': 'Asia',
    'Georgia': 'Asia', 'Hong Kong S.A.R. of China': 'Asia', 'Hong Kong': 'Asia',
    'India': 'Asia', 'Indonesia': 'Asia', 'Iran': 'Asia', 'Iraq': 'Asia',
    'Israel': 'Asia', 'Japan': 'Asia', 'Jordan': 'Asia', 'Kazakhstan': 'Asia',
    'Kuwait': 'Asia', 'Kyrgyzstan': 'Asia', 'Laos': 'Asia', 'Lebanon': 'Asia',
    'Malaysia': 'Asia', 'Maldives': 'Asia', 'Mongolia': 'Asia', 'Myanmar': 'Asia',
    'Nepal': 'Asia', 'Oman': 'Asia', 'Pakistan': 'Asia', 'Palestinian Territories': 'Asia',
    'Philippines': 'Asia', 'Qatar': 'Asia', 'Saudi Arabia': 'Asia', 'Singapore': 'Asia',
    'South Korea': 'Asia', 'Sri Lanka': 'Asia', 'Syria': 'Asia', 'Taiwan Province of China': 'Asia',
    'Taiwan': 'Asia', 'Tajikistan': 'Asia', 'Thailand': 'Asia', 'Turkey': 'Asia',
    'Turkmenistan': 'Asia', 'United Arab Emirates': 'Asia', 'Uzbekistan': 'Asia',
    'Vietnam': 'Asia', 'Yemen': 'Asia',

    # Africa
    'Algeria': 'Africa', 'Angola': 'Africa', 'Benin': 'Africa', 'Botswana': 'Africa',
    'Burkina Faso': 'Africa', 'Burundi': 'Africa', 'Cameroon': 'Africa',
    'Central African Republic': 'Africa', 'Chad': 'Africa', 'Comoros': 'Africa',
    'Congo (Brazzaville)': 'Africa', 'Congo (Kinshasa)': 'Africa', 'Egypt': 'Africa',
    'Ethiopia': 'Africa', 'Gabon': 'Africa', 'Gambia': 'Africa', 'Ghana': 'Africa',
    'Guinea': 'Africa', 'Ivory Coast': 'Africa', 'Kenya': 'Africa', 'Lesotho': 'Africa',
    'Liberia': 'Africa', 'Libya': 'Africa', 'Madagascar': 'Africa', 'Malawi': 'Africa',
    'Mali': 'Africa', 'Mauritania': 'Africa', 'Mauritius': 'Africa', 'Morocco': 'Africa',
    'Mozambique': 'Africa', 'Namibia': 'Africa', 'Niger': 'Africa', 'Nigeria': 'Africa',
    'Rwanda': 'Africa', 'Senegal': 'Africa', 'Sierra Leone': 'Africa', 'Somalia': 'Africa',
    'Somaliland region': 'Africa', 'South Africa': 'Africa', 'South Sudan': 'Africa',
    'Sudan': 'Africa', 'Tanzania': 'Africa', 'Togo': 'Africa', 'Tunisia': 'Africa',
    'Uganda': 'Africa', 'Zambia': 'Africa', 'Zimbabwe': 'Africa', 'Djibouti': 'Africa',
    'Swaziland': 'Africa',

    # Americas
    'Argentina': 'Americas', 'Belize': 'Americas', 'Bolivia': 'Americas', 'Brazil': 'Americas',
    'Canada': 'Americas', 'Chile': 'Americas', 'Colombia': 'Americas', 'Costa Rica': 'Americas',
    'Dominican Republic': 'Americas', 'Ecuador': 'Americas', 'El Salvador': 'Americas',
    'Guatemala': 'Americas', 'Haiti': 'Americas', 'Honduras': 'Americas', 'Jamaica': 'Americas',
    'Mexico': 'Americas', 'Nicaragua': 'Americas', 'Panama': 'Americas', 'Paraguay': 'Americas',
    'Peru': 'Americas', 'Trinidad and Tobago': 'Americas', 'United States': 'Americas',
    'Uruguay': 'Americas', 'Venezuela': 'Americas', 'Guyana': 'Americas', 'Suriname': 'Americas',
    'Cuba': 'Americas',

    # Oceania
    'Australia': 'Oceania', 'New Zealand': 'Oceania', 'Papua New Guinea': 'Oceania',
    'Fiji': 'Oceania', 'Samoa': 'Oceania', 'Vanuatu': 'Oceania', 'Solomon Islands': 'Oceania',
    'Tonga': 'Oceania', 'Kiribati': 'Oceania',
}


def load_data():
    """Load the raw happiness data."""
    print("=" * 80)
    print("DATA PREPROCESSING - World Happiness Report")
    print("=" * 80)

    print(f"\nLoading data from: {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE, encoding='utf-8-sig')  # Handle BOM
    print(f"✓ Loaded {len(df):,} rows × {len(df.columns)} columns")
    print(f"  Date range: {df['year'].min()} - {df['year'].max()}")
    print(f"  Countries: {df['Country name'].nunique()}")

    return df


def clean_column_names(df):
    """Standardize column names."""
    print("\n" + "-" * 80)
    print("Cleaning column names...")

    # Rename columns to snake_case
    df.columns = df.columns.str.strip()  # Remove whitespace

    # Create a mapping for cleaner names
    rename_map = {
        'Country name': 'country',
        'Life Ladder': 'life_ladder',
        'Log GDP per capita': 'log_gdp_per_capita',
        'Social support': 'social_support',
        'Healthy life expectancy at birth': 'healthy_life_expectancy',
        'Freedom to make life choices': 'freedom',
        'Generosity': 'generosity',
        'Perceptions of corruption': 'corruption_perception',
        'Positive affect': 'positive_affect',
        'Negative affect': 'negative_affect',
    }

    df = df.rename(columns=rename_map)
    print(f"✓ Column names standardized")

    return df


def handle_missing_values(df):
    """Handle missing values in the dataset."""
    print("\n" + "-" * 80)
    print("Handling missing values...")

    # Report missing values
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)

    print("\nMissing values by column:")
    for col in df.columns:
        if missing[col] > 0:
            print(f"  {col:30s}: {missing[col]:4d} ({missing_pct[col]:5.2f}%)")

    # Strategy: Keep rows, as missing values are relatively low (<6%)
    # We'll handle them in visualizations as needed
    print(f"\n✓ Strategy: Keeping all rows, handling missing values in analysis")
    print(f"  Total rows retained: {len(df):,}")

    return df


def create_derived_features(df):
    """Create new features for analysis."""
    print("\n" + "-" * 80)
    print("Creating derived features...")

    # 1. Continent mapping
    df['continent'] = df['country'].map(COUNTRY_TO_CONTINENT)
    unmapped = df[df['continent'].isnull()]['country'].unique()
    if len(unmapped) > 0:
        print(f"\n  Warning: {len(unmapped)} countries without continent mapping:")
        for country in unmapped[:10]:  # Show first 10
            print(f"    - {country}")
        # Assign 'Other' to unmapped countries
        df['continent'] = df['continent'].fillna('Other')

    continent_counts = df['continent'].value_counts()
    print(f"\n  Continent distribution:")
    for continent, count in continent_counts.items():
        print(f"    {continent:15s}: {count:4d} observations")

    # 2. GDP category (based on World Bank income classification)
    # Low: < 8.5, Lower-Middle: 8.5-9.5, Upper-Middle: 9.5-10.5, High: > 10.5
    df['gdp_category'] = pd.cut(
        df['log_gdp_per_capita'],
        bins=[-np.inf, 8.5, 9.5, 10.5, np.inf],
        labels=['Low income', 'Lower-middle income', 'Upper-middle income', 'High income']
    )

    # 3. Happiness category
    df['happiness_category'] = pd.cut(
        df['life_ladder'],
        bins=[0, 4, 5, 6, 10],
        labels=['Low happiness', 'Medium-low happiness', 'Medium-high happiness', 'High happiness']
    )

    print(f"\n✓ Created 3 derived features:")
    print(f"  - continent (geographic region)")
    print(f"  - gdp_category (income level)")
    print(f"  - happiness_category (happiness level)")

    return df


def validate_data(df):
    """Validate the cleaned dataset."""
    print("\n" + "-" * 80)
    print("Validating cleaned data...")

    # Check for duplicates
    duplicates = df.duplicated(subset=['country', 'year']).sum()
    print(f"\n  Duplicate country-year pairs: {duplicates}")

    # Check value ranges
    print(f"\n  Value ranges:")
    print(f"    Life Ladder: {df['life_ladder'].min():.2f} - {df['life_ladder'].max():.2f}")
    print(f"    Log GDP: {df['log_gdp_per_capita'].min():.2f} - {df['log_gdp_per_capita'].max():.2f}")
    print(f"    Social Support: {df['social_support'].min():.2f} - {df['social_support'].max():.2f}")

    # Data quality score
    completeness = (1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100
    print(f"\n  Overall data completeness: {completeness:.1f}%")

    print(f"\n✓ Data validation complete")

    return df


def save_cleaned_data(df):
    """Save the cleaned dataset."""
    print("\n" + "-" * 80)
    print("Saving cleaned data...")

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"✓ Saved to: {OUTPUT_FILE}")
    print(f"  Rows: {len(df):,}")
    print(f"  Columns: {len(df.columns)}")

    return df


def print_summary(df):
    """Print final summary statistics."""
    print("\n" + "=" * 80)
    print("PREPROCESSING COMPLETE - Summary Statistics")
    print("=" * 80)

    print(f"\nDataset Overview:")
    print(f"  Total observations: {len(df):,}")
    print(f"  Time period: {df['year'].min()} - {df['year'].max()}")
    print(f"  Countries: {df['country'].nunique()}")
    print(f"  Continents: {df['continent'].nunique()}")

    print(f"\nKey Variables (mean ± std):")
    for col in ['life_ladder', 'log_gdp_per_capita', 'social_support', 'freedom']:
        mean = df[col].mean()
        std = df[col].std()
        print(f"  {col:25s}: {mean:6.3f} ± {std:5.3f}")

    print(f"\n{'=' * 80}\n")


def main():
    """Main preprocessing pipeline."""
    # Load data
    df = load_data()

    # Clean and process
    df = clean_column_names(df)
    df = handle_missing_values(df)
    df = create_derived_features(df)
    df = validate_data(df)

    # Save
    df = save_cleaned_data(df)

    # Summary
    print_summary(df)

    return df


if __name__ == "__main__":
    df = main()
