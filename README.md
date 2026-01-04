# Visualization Final Project

Exploratory data visualization of the World Happiness Report dataset (2005-2020),
with a LaTeX report and reproducible figure generation scripts.

## Contents

- `Data_visualization_final_project/main.tex`: final report source
- `Data_visualization_final_project/references.bib`: references used in the report
- `scripts/`: data prep and figure generation scripts (run in order)
- `data/`: raw and cleaned datasets plus map data
- `figures/`: generated figures used in the report

## Setup

Python 3.12 is required. If you use `uv`:

```sh
uv venv
source .venv/bin/activate
uv sync
```

## Reproduce figures

Run the scripts in order:

```sh
uv run python scripts/1_data_preprocessing.py
uv run python scripts/2_q1_global_distribution.py
uv run python scripts/3_q2_gdp_happiness.py
uv run python scripts/4_q3_factors_analysis.py
uv run python scripts/5_q4_regional_comparison.py
```

Figures will be written to `figures/`.

## Build the report

```sh
cd Data_visualization_final_project
latexmk -pdf main.tex
```

## Data notes

- The happiness dataset comes from Kaggle:
  https://www.kaggle.com/datasets/ajaypalsinghlo/world-happiness-report-2021
- The world map uses Natural Earth:
  `data/ne_110m_admin_0_countries.zip`
