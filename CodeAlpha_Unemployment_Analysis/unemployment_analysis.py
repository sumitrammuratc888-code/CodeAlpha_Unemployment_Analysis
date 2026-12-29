"""
CodeAlpha Data Science Internship - Task 2: Unemployment Analysis
Analyzes multi-year unemployment trends, Covid-19 lockdown shock,
seasonal/regional patterns, rural vs urban disparities, and policy insights.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""
    for directory in (DATA_DIR, OUTPUT_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def generate_realistic_dataset(csv_path: Path) -> pd.DataFrame:
    """
    Generate a realistic multi-year Indian state-wise monthly unemployment dataset
    (2019-2023) including the 2020 Covid-19 lockdown spike, rural vs urban areas,
    labour participation rate, and seasonal variations.
    """
    rng = np.random.default_rng(42)

    states = {
        "Haryana": 18.5,
        "Rajasthan": 14.2,
        "Bihar": 12.8,
        "Jharkhand": 11.9,
        "Delhi": 10.6,
        "Uttar Pradesh": 8.4,
        "Maharashtra": 6.2,
        "Tamil Nadu": 5.8,
        "Karnataka": 4.9,
        "Gujarat": 4.1,
        "Kerala": 9.3,
        "West Bengal": 7.5,
    }
    areas = ["Urban", "Rural"]
    dates = pd.date_range(start="2019-01-01", end="2023-12-01", freq="MS")

    rows = []
    for date in dates:
        month = date.month
        year = date.year
        # Seasonal wave: higher unemployment in summer/pre-monsoon (Apr-Jun) and post-harvest
        seasonal_offset = 1.4 * np.sin(2 * np.pi * (month - 2) / 12.0)

        # Covid-19 shock: acute spike in Apr-Jun 2020, second wave May 2021
        covid_shock = 0.0
        if year == 2020 and month in (4, 5, 6):
            covid_shock = {4: 15.5, 5: 17.8, 6: 10.2}[month]
        elif year == 2020 and month in (7, 8, 9):
            covid_shock = 4.2
        elif year == 2021 and month in (4, 5, 6):
            covid_shock = 5.4
        elif year >= 2022:
            covid_shock = -0.6

        for state, base_rate in states.items():
            for area in areas:
                area_offset = 1.8 if area == "Urban" else -1.1
                urban_covid_extra = 2.6 if (area == "Urban" and covid_shock > 5) else 0.0

                unemp_rate = max(
                    1.2,
                    base_rate
                    + area_offset
                    + seasonal_offset
                    + covid_shock
                    + urban_covid_extra
                    + rng.normal(0, 1.1),
                )

                base_lpr = 41.5 if area == "Rural" else 37.8
                lpr = np.clip(
                    base_lpr - 0.25 * covid_shock + rng.normal(0, 1.5),
                    25.0,
                    60.0,
                )

                # Estimated employed population (millions, scaled realistically)
                emp_base = 12.0 if area == "Rural" else 7.5
                employed = max(
                    0.8,
                    emp_base * (1 - unemp_rate / 100.0) * (lpr / 40.0) + rng.normal(0, 0.35),
                )

                rows.append({
                    "Region": state,
                    "Date": date.strftime("%Y-%m-%d"),
                    "Frequency": "Monthly",
                    "Estimated Unemployment Rate (%)": round(float(unemp_rate), 2),
                    "Estimated Employed (Millions)": round(float(employed), 2),
                    "Estimated Labour Participation Rate (%)": round(float(lpr), 2),
                    "Area": area,
                })

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    print(f"Generated realistic dataset at {csv_path.relative_to(BASE_DIR)} | Shape: {df.shape}")
    return df


def load_and_clean_data() -> pd.DataFrame:
    """
    Load unemployment CSV if present in data/ or workspace; otherwise generate one.
    Standardizes column names so CodeAlpha's official CSV can be swapped in easily.
    """
    candidate_paths = [
        DATA_DIR / "unemployment_data.csv",
        DATA_DIR / "Unemployment in India.csv",
        DATA_DIR / "Unemployment_Rate_upto_11_2020.csv",
        BASE_DIR / "unemployment_data.csv",
    ]
    existing_path = next((p for p in candidate_paths if p.exists()), None)

    if existing_path is not None:
        df = pd.read_csv(existing_path)
        print(f"Loaded existing dataset from {existing_path.relative_to(BASE_DIR)} | Shape: {df.shape}")
    else:
        df = generate_realistic_dataset(DATA_DIR / "unemployment_data.csv")

    # Clean column names (strip whitespace and normalize)
    df.columns = [col.strip() for col in df.columns]
    rename_map = {
        "Region": "State",
        " Date": "Date",
        "Estimated Unemployment Rate (%)": "Unemployment_Rate",
        "Estimated Employed": "Employed",
        "Estimated Employed (Millions)": "Employed",
        "Estimated Labour Participation Rate (%)": "Labour_Participation_Rate",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # Drop missing values and parse dates
    df = df.dropna().copy()
    df["Date"] = pd.to_datetime(df["Date"].astype(str).str.strip(), dayfirst=False, errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Month_Name"] = df["Date"].dt.strftime("%b")

    # Categorize Covid-19 periods
    def classify_period(dt: pd.Timestamp) -> str:
        if dt < pd.Timestamp("2020-03-01"):
            return "Pre-Covid (2019-Feb 2020)"
        if dt <= pd.Timestamp("2021-06-30"):
            return "During-Covid (Mar 2020-Jun 2021)"
        return "Post-Covid (Jul 2021-2023)"

    df["Period"] = df["Date"].apply(classify_period)
    return df


def create_visualizations(df: pd.DataFrame) -> dict:
    """Generate and save all unemployment analysis charts."""
    sns.set_theme(style="whitegrid")

    # 1. Pre-Covid vs During-Covid vs Post-Covid monthly trend
    monthly_trend = df.groupby("Date", as_index=False)["Unemployment_Rate"].mean()
    fig, ax = plt.subplots(figsize=(12, 5.5))
    sns.lineplot(data=monthly_trend, x="Date", y="Unemployment_Rate", linewidth=2.2, color="#1f77b4", ax=ax)
    ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2021-06-30"), color="#ff7f0e", alpha=0.18, label="Covid-19 Period")
    ax.set_title("Unemployment Rate Trend: Pre-Covid, During-Covid & Post-Covid", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Mean Unemployment Rate (%)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "covid_impact_trends.png", dpi=150)
    plt.close(fig)

    # 2. State-wise average unemployment rate bar chart
    state_avg = (
        df.groupby("State", as_index=False)["Unemployment_Rate"]
        .mean()
        .sort_values("Unemployment_Rate", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=state_avg, x="Unemployment_Rate", y="State", hue="State", palette="viridis", legend=False, ax=ax)
    ax.set_title("Average Unemployment Rate by State (2019-2023)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Mean Unemployment Rate (%)")
    ax.set_ylabel("State")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "statewise_unemployment.png", dpi=150)
    plt.close(fig)

    # 3. Monthly seasonality line plot across years
    month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    seasonal = (
        df.groupby(["Year", "Month", "Month_Name"], as_index=False)["Unemployment_Rate"]
        .mean()
        .sort_values("Month")
    )
    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.lineplot(data=seasonal, x="Month_Name", y="Unemployment_Rate", hue="Year", marker="o", palette="tab10", ax=ax)
    ax.set_xticks(range(12))
    ax.set_xticklabels(month_order)
    ax.set_title("Monthly Seasonality in Unemployment Rate by Year", fontsize=13, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean Unemployment Rate (%)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "monthly_seasonality.png", dpi=150)
    plt.close(fig)

    # 4. Rural vs Urban comparison
    if "Area" in df.columns:
        area_period = df.groupby(["Period", "Area"], as_index=False)["Unemployment_Rate"].mean()
        period_order = [
            "Pre-Covid (2019-Feb 2020)",
            "During-Covid (Mar 2020-Jun 2021)",
            "Post-Covid (Jul 2021-2023)",
        ]
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.barplot(
            data=area_period,
            x="Period",
            y="Unemployment_Rate",
            hue="Area",
            order=period_order,
            palette="Set2",
            ax=ax,
        )
        ax.set_title("Rural vs Urban Unemployment Rate Across Covid-19 Phases", fontsize=13, fontweight="bold")
        ax.set_xlabel("Phase")
        ax.set_ylabel("Mean Unemployment Rate (%)")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "rural_vs_urban.png", dpi=150)
        plt.close(fig)

    # 5. Correlation heatmap
    numeric_cols = ["Unemployment_Rate", "Employed", "Labour_Participation_Rate", "Year", "Month"]
    available_numeric = [c for c in numeric_cols if c in df.columns]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    corr = df[available_numeric].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True, linewidths=0.5, ax=ax)
    ax.set_title("Correlation Heatmap of Labour Market Indicators", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # Compute summary metrics for reporting
    period_means = df.groupby("Period")["Unemployment_Rate"].mean().to_dict()
    area_means = df.groupby("Area")["Unemployment_Rate"].mean().to_dict() if "Area" in df.columns else {}
    peak_row = monthly_trend.loc[monthly_trend["Unemployment_Rate"].idxmax()]

    return {
        "overall_mean": float(df["Unemployment_Rate"].mean()),
        "period_means": period_means,
        "area_means": area_means,
        "top_state": state_avg.iloc[0]["State"],
        "top_state_rate": float(state_avg.iloc[0]["Unemployment_Rate"]),
        "lowest_state": state_avg.iloc[-1]["State"],
        "lowest_state_rate": float(state_avg.iloc[-1]["Unemployment_Rate"]),
        "peak_date": peak_row["Date"].strftime("%Y-%m"),
        "peak_rate": float(peak_row["Unemployment_Rate"]),
    }


def print_insights(summary: dict) -> None:
    """Print Key Findings & Policy Insights to the console."""
    print("\n================ KEY FINDINGS & POLICY INSIGHTS ================")
    print(f"Overall Average Unemployment Rate (2019-2023): {summary['overall_mean']:.2f}%")
    for period, val in summary["period_means"].items():
        print(f"  - {period}: {val:.2f}%")
    print(f"Peak Monthly Unemployment: {summary['peak_rate']:.2f}% in {summary['peak_date']}")
    if summary["area_means"]:
        for area, val in summary["area_means"].items():
            print(f"  - {area} Average: {val:.2f}%")
    print(f"Highest State Average: {summary['top_state']} ({summary['top_state_rate']:.2f}%)")
    print(f"Lowest State Average: {summary['lowest_state']} ({summary['lowest_state_rate']:.2f}%)")
    print("\nPolicy Recommendations:")
    print("1. Urban Shock Resilience: Strengthen urban employment safety nets and gig-worker protections during economic disruptions.")
    print("2. Regional Targeting: Focus industrial diversification and vocational skilling in high-unemployment states.")
    print("3. Seasonal Mitigation: Align rural public works (e.g., MGNREGA) and MSME credit cycles with Q2 (Apr-Jun) seasonal spikes.")
    print("4. Labour Participation Boost: Expand female and youth workforce participation via targeted apprenticeship programs.")
    print("================================================================")


def main() -> None:
    ensure_directories()
    df = load_and_clean_data()
    print(f"Cleaned dataset shape: {df.shape}")
    summary = create_visualizations(df)
    print_insights(summary)
    print("\nAll Unemployment Analysis outputs generated successfully.")


if __name__ == "__main__":
    main()
