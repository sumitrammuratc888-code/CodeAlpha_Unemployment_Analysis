# CodeAlpha - Unemployment Analysis with Python (Task 2)

## Project Overview
This project analyzes multi-year state-wise unemployment data to uncover structural trends, quantify the economic shock of the **Covid-19 lockdown**, compare **rural vs. urban** disparities, examine **monthly seasonality**, and translate data findings into actionable socio-economic policy insights.

## Tech Stack
- **Language:** Python 3.x
- **Data Manipulation:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Notebook:** Jupyter (`nbformat`)

## Dataset Description
- **File:** `data/unemployment_data.csv` (auto-generated if no official CSV is present in `data/`, with modular column mapping so CodeAlpha's official CSV can be dropped in seamlessly).
- **Shape:** 1,440 rows × 7 columns covering **12 Indian states** across **Urban** and **Rural** areas on a monthly basis from **2019 to 2023** (60 months).
- **Key Columns:** `Region` (`State`), `Date`, `Frequency`, `Estimated Unemployment Rate (%)`, `Estimated Employed (Millions)`, `Estimated Labour Participation Rate (%)`, `Area`.

## Methodology
1. **Modular Data Loading & Cleaning:** Automatically detects existing CSV files in `data/` or generates a realistic 2019–2023 dataset; standardizes column names, strips whitespace, drops missing values, parses dates, and classifies observations into **Pre-Covid**, **During-Covid**, and **Post-Covid** phases.
2. **Trend & Impact Analysis:** Tracks monthly mean unemployment trajectories and highlights the Covid-19 shock window.
3. **Regional, Area & Seasonal Profiling:** Compares state-level averages, rural vs. urban rates across pandemic phases, and month-of-year seasonality.
4. **Correlation Analysis & Policy Synthesis:** Evaluates relationships among unemployment, employment, and labour participation rates, and prints a structured policy brief.

## Key Results & Policy Insights
- **Overall Mean Unemployment Rate (2019–2023):** `10.96%`
- **Covid-19 Phase Comparison:**
  - **Pre-Covid (2019–Feb 2020):** `9.82%`
  - **During-Covid (Mar 2020–Jun 2021):** `15.09%`
  - **Post-Covid (Jul 2021–2023):** `9.30%`
- **Peak Monthly Unemployment:** `30.05%` in **May 2020 (`2020-05`)** during the nationwide lockdown.
- **Rural vs. Urban Divide:** Urban average (`12.51%`) exceeded Rural average (`9.42%`), with urban labour markets experiencing sharper lockdown shocks.
- **Regional Extremes:** Highest average in **Haryana (`19.94%`)**; lowest average in **Gujarat (`5.63%`)**.

### Policy Recommendations
1. **Urban Shock Resilience:** Strengthen urban employment safety nets and gig-worker protections during economic disruptions.
2. **Regional Targeting:** Focus industrial diversification and vocational skilling in persistently high-unemployment states.
3. **Seasonal Mitigation:** Align rural public works (e.g., MGNREGA) and MSME credit cycles with Q2 (Apr–Jun) seasonal spikes.
4. **Labour Participation Boost:** Expand female and youth workforce participation via targeted apprenticeship programs.

## How to Run
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the analysis script
python unemployment_analysis.py
```
To use CodeAlpha's official CSV, place it inside `data/` (e.g., `data/unemployment_data.csv` or `data/Unemployment in India.csv`) and re-run.

## Folder Structure
```text
CodeAlpha_Unemployment_Analysis/
├── data/
│   └── unemployment_data.csv
├── outputs/
│   ├── correlation_heatmap.png
│   ├── covid_impact_trends.png
│   ├── monthly_seasonality.png
│   ├── rural_vs_urban.png
│   └── statewise_unemployment.png
├── README.md
├── requirements.txt
├── unemployment_analysis.ipynb
└── unemployment_analysis.py
```
