# -*- coding: utf-8 -*-
"""
AI Data Explorer: Crop Yield Analysis for Punjab, Pakistan
==========================================================
Problem : Which districts / conditions give low crop yield, and what should
          farmers and the agriculture department do about it?
Tools   : Python (variables, loops, functions, if/else, file handling),
          NumPy (statistics, slicing, vectorized ops), Pandas (cleaning,
          filtering, sorting, groupby), scikit-learn (optional ML extension).

How to run (Google Colab or local):
    python agri_data_explorer.py
It creates: agri_data.csv         (original, messy dataset)
            cleaned_agri_data.csv (cleaned + rule flags)
            report.txt            (summary report)

NOTE: The dataset is SYNTHETIC (generated with realistic ranges) so the project
runs anywhere. If you get a real CSV (Kaggle / PBS / Punjab Agriculture Dept)
with the same column names, put it in the same folder as agri_data.csv and the
script will use it instead of generating one.
"""
import os
import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# Settings (thresholds used by the decision rules)
# -----------------------------------------------------------------------------
RAW_FILE = "agri_data.csv"
CLEAN_FILE = "cleaned_agri_data.csv"
REPORT_FILE = "report.txt"

DROUGHT_MM = 200     # rainfall below this = drought risk
HEAT_C = 38          # temperature above this = heat stress
LOW_FERT_KG = 50     # fertilizer below this = under-fertilized

report_lines = []    # everything we print is also saved here for report.txt


def say(text=""):
    """Print a line and also keep it for the saved report."""
    print(text)
    report_lines.append(str(text))


def section(title):
    say()
    say("=" * 70)
    say(title)
    say("=" * 70)


# -----------------------------------------------------------------------------
# TASK 1: DATA HANDLING
# -----------------------------------------------------------------------------
def generate_dataset(path=RAW_FILE, seed=42):
    """Create a realistic (synthetic) crop dataset using lists/dicts + loops.
    Deliberately adds missing values and duplicate rows to practise cleaning."""
    rng = np.random.default_rng(seed)

    # district -> rainfall factor (drier south gets lower rainfall)
    districts = {
        "Sahiwal": 1.00, "Multan": 0.85, "Faisalabad": 0.95, "Lahore": 1.10,
        "Bahawalpur": 0.75, "Rahim Yar Khan": 0.80, "Okara": 1.00,
        "Sargodha": 0.95,
    }
    # crop -> typical base yield (tons per acre)
    crops = {"Wheat": 1.30, "Cotton": 0.70, "Rice": 1.20}

    rows = []
    for district, rain_factor in districts.items():
        for year in range(2015, 2025):
            for crop, base_yield in crops.items():
                rainfall = float(np.clip(rng.normal(400 * rain_factor, 110), 80, 900))
                fertilizer = float(np.clip(rng.normal(90, 28), 15, 170))
                temperature = float(np.clip(rng.normal(30, 5), 18, 45))
                area = int(rng.integers(5000, 30000))
                # yield rises with rain/fertilizer/years, falls with extreme heat
                factor = (1
                          + 0.0006 * (rainfall - 400)
                          + 0.004 * (fertilizer - 90)
                          - 0.04 * max(temperature - 36, 0)
                          + 0.01 * (year - 2015))
                yield_pa = base_yield * factor + rng.normal(0, 0.05 * base_yield)
                yield_pa = max(yield_pa, 0.1)
                rows.append({
                    "district": district,
                    "year": year,
                    "crop": crop,
                    "area_acres": area,
                    "rainfall_mm": round(rainfall, 1),
                    "fertilizer_kg": round(fertilizer, 1),
                    "temperature_c": round(temperature, 1),
                    "production_tons": round(yield_pa * area, 1),
                })

    df = pd.DataFrame(rows)

    # make the data "messy" like real-world data
    df.loc[rng.choice(df.index, size=12, replace=False), "rainfall_mm"] = np.nan
    df.loc[rng.choice(df.index, size=10, replace=False), "fertilizer_kg"] = np.nan
    duplicates = df.sample(6, random_state=seed)
    df = pd.concat([df, duplicates], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    df.to_csv(path, index=False)
    return path


def load_data(path=RAW_FILE):
    """Load the CSV (generate it first if it does not exist)."""
    if not os.path.exists(path):
        generate_dataset(path)
        print("[info] Dataset not found, generated a new one:", path)
    return pd.read_csv(path)


def preview_raw_file(path=RAW_FILE, n_lines=4):
    """File handling: read the first lines of the CSV with open()."""
    with open(path, "r", encoding="utf-8") as f:
        lines = [next(f).strip() for _ in range(n_lines)]
    return lines


# -----------------------------------------------------------------------------
# TASK 2: NUMPY PROCESSING
# -----------------------------------------------------------------------------
def numpy_analysis(df):
    rain = df["rainfall_mm"].to_numpy(dtype=float)
    fert = df["fertilizer_kg"].to_numpy(dtype=float)
    temp = df["temperature_c"].to_numpy(dtype=float)
    area = df["area_acres"].to_numpy(dtype=float)
    prod = df["production_tons"].to_numpy(dtype=float)

    say("Raw data still has NaN, so we use NaN-aware NumPy functions.")
    for name, arr in [("Rainfall (mm)", rain), ("Fertilizer (kg)", fert),
                      ("Temperature (C)", temp)]:
        say("{:<16} mean={:8.2f} median={:8.2f} std={:7.2f} min={:7.2f} max={:7.2f}".format(
            name, np.nanmean(arr), np.nanmedian(arr), np.nanstd(arr),
            np.nanmin(arr), np.nanmax(arr)))

    # Indexing and slicing
    say()
    say("Indexing / slicing on rainfall array:")
    say("  First 5 values   : " + str(rain[:5]))
    say("  Last 3 values    : " + str(rain[-3:]))
    say("  Every 50th value : " + str(rain[::50]))

    # Vectorized operations (no loops)
    yield_arr = prod / area                      # tons per acre
    say()
    say("Vectorized: yield per acre = production / area")
    say("  Mean yield = {:.3f} t/acre, max = {:.3f}, min = {:.3f}".format(
        yield_arr.mean(), yield_arr.max(), yield_arr.min()))
    say("  Records with rainfall < {} mm   : {}".format(DROUGHT_MM, int(np.sum(rain < DROUGHT_MM))))
    say("  Records with temperature > {} C: {}".format(HEAT_C, int(np.sum(temp > HEAT_C))))
    say("  Total area covered : {:,.0f} acres".format(area.sum()))


# -----------------------------------------------------------------------------
# TASK 3: PANDAS ANALYSIS
# -----------------------------------------------------------------------------
def pandas_cleaning(df):
    say("Shape before cleaning : {}".format(df.shape))
    say("Missing values per column:")
    say(df.isnull().sum().to_string())
    n_dup = int(df.duplicated().sum())
    say("Duplicate rows : {}".format(n_dup))

    df = df.drop_duplicates().reset_index(drop=True)
    # missing rainfall -> median of the same district; fertilizer -> overall median
    df["rainfall_mm"] = df["rainfall_mm"].fillna(
        df.groupby("district")["rainfall_mm"].transform("median"))
    df["rainfall_mm"] = df["rainfall_mm"].fillna(df["rainfall_mm"].median())
    df["fertilizer_kg"] = df["fertilizer_kg"].fillna(df["fertilizer_kg"].median())

    # new column using vectorized NumPy division
    df["yield_per_acre"] = np.round(
        df["production_tons"].to_numpy() / df["area_acres"].to_numpy(), 3)

    say("Shape after cleaning  : {}".format(df.shape))
    say("Missing values left   : {}".format(int(df.isnull().sum().sum())))
    return df


def pandas_patterns(df):
    say("Structure of the DataFrame (df.info()):")
    import io
    buffer = io.StringIO()
    df.info(buf=buffer)
    say(buffer.getvalue())

    say("Summary statistics (df.describe()):")
    say(df[["rainfall_mm", "fertilizer_kg", "temperature_c",
            "yield_per_acre"]].describe().round(2).to_string())

    # Filter
    wheat = df[df["crop"] == "Wheat"]
    say()
    say("Filter: Wheat records = {}, average wheat yield = {:.3f} t/acre".format(
        len(wheat), wheat["yield_per_acre"].mean()))

    # Sort
    say()
    say("Top 5 records by yield per acre:")
    say(df.sort_values("yield_per_acre", ascending=False)
          [["district", "year", "crop", "yield_per_acre"]].head(5).to_string(index=False))

    # Group
    say()
    say("Average yield per acre by crop:")
    say(df.groupby("crop")["yield_per_acre"].mean().round(3).to_string())
    say()
    say("Average yield per acre by district:")
    say(df.groupby("district")["yield_per_acre"].mean().sort_values(ascending=False)
          .round(3).to_string())


# -----------------------------------------------------------------------------
# TASK 4: PROBLEM-SOLVING LOGIC (decision rules)
# -----------------------------------------------------------------------------
def add_relative_yield(df):
    """Yield compared with the average of the same crop (fair comparison)."""
    grp = df.groupby("crop")["yield_per_acre"]
    df["yield_z"] = (df["yield_per_acre"] - grp.transform("mean")) / grp.transform("std")
    df["yield_vs_avg_pct"] = (df["yield_per_acre"] / grp.transform("mean") - 1) * 100
    return df


def classify_record(row):
    """Apply the decision rules to one record."""
    problems, notes, advice = [], [], []

    # Rule 1: drought risk
    if row["rainfall_mm"] < DROUGHT_MM:
        problems.append("Drought risk")
        advice.append("arrange canal/tubewell irrigation")
    # Rule 2: heat stress
    if row["temperature_c"] > HEAT_C:
        problems.append("Heat stress")
        advice.append("shift sowing date or use heat-tolerant variety")
    # Rule 3: under-fertilized
    if row["fertilizer_kg"] < LOW_FERT_KG:
        problems.append("Low fertilizer")
        advice.append("increase fertilizer to recommended dose")
    # Rule 4: unusually low yield (z-score below -1.5)
    if row["yield_z"] < -1.5:
        problems.append("Low yield")
        advice.append("inspect soil, seed quality and water management")
    # Rule 5: unusually high yield (outlier, verify the data)
    if row["yield_z"] > 2:
        notes.append("Unusually high yield")
        advice.append("verify data entry; study what worked here")

    if len(problems) >= 2:
        status = "Critical"
    elif len(problems) == 1:
        status = "Warning"
    else:
        status = "Normal"

    return pd.Series({
        "flags": ", ".join(problems + notes) if (problems or notes) else "None",
        "status": status,
        "advice": "; ".join(advice) if advice else "No action needed",
    })


# -----------------------------------------------------------------------------
# TASK 6: AI EXTENSION (simple predictive model)
# -----------------------------------------------------------------------------
def train_model(df):
    """Predict yield_per_acre from weather, fertilizer, area, year and crop."""
    try:
        from sklearn.linear_model import LinearRegression
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import r2_score, mean_absolute_error
    except ImportError:
        return None

    features = pd.get_dummies(
        df[["rainfall_mm", "fertilizer_kg", "temperature_c",
            "area_acres", "year", "crop"]],
        columns=["crop"], dtype=float)
    target = df["yield_per_acre"]

    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    pred = model.predict(X_test)

    sample = pd.DataFrame([{"rainfall_mm": 350, "fertilizer_kg": 100,
                            "temperature_c": 28, "area_acres": 15000,
                            "year": 2025, "crop": "Wheat"}])
    sample = pd.get_dummies(sample, columns=["crop"], dtype=float).reindex(
        columns=features.columns, fill_value=0)

    return {
        "r2": r2_score(y_test, pred),
        "mae": mean_absolute_error(y_test, pred),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "sample_prediction": float(model.predict(sample)[0]),
    }


# -----------------------------------------------------------------------------
# MAIN PROGRAM
# -----------------------------------------------------------------------------
def main():
    section("PROBLEM, METHODS AND AI APPLICATION (SHORT EXPLANATION)")
    say("Problem : Crop yield in Punjab varies a lot between districts and years.")
    say("          Farmers and the agriculture department need to know where and")
    say("          why yield is low (drought, heat, low fertilizer) to act early.")
    say("Methods : Python logic + NumPy statistics + Pandas cleaning/grouping +")
    say("          5 rule-based checks that flag risky records and give advice.")
    say("AI use  : The cleaned data can train a regression model that predicts")
    say("          yield before the season, so irrigation and fertilizer can be")
    say("          planned in advance (see the AI Extension section).")

    # Task 1
    section("TASK 1: DATA HANDLING")
    if not os.path.exists(RAW_FILE):
        generate_dataset(RAW_FILE)
        say("Original dataset created: " + RAW_FILE)
    say("First lines of the raw CSV (read with open()):")
    for line in preview_raw_file():
        say("  " + line)
    df = load_data(RAW_FILE)
    say("Loaded {} rows and {} columns.".format(*df.shape))

    # Task 2
    section("TASK 2: NUMPY PROCESSING")
    numpy_analysis(df)

    # Task 3
    section("TASK 3: PANDAS ANALYSIS - CLEANING")
    df = pandas_cleaning(df)
    section("TASK 3: PANDAS ANALYSIS - PATTERNS")
    pandas_patterns(df)

    # Task 4
    section("TASK 4: RULES AND CLASSIFICATION")
    df = add_relative_yield(df)
    df = df.join(df.apply(classify_record, axis=1))
    say("Rules used:")
    say("  1. Rainfall < {} mm    -> Drought risk".format(DROUGHT_MM))
    say("  2. Temperature > {} C  -> Heat stress".format(HEAT_C))
    say("  3. Fertilizer < {} kg  -> Low fertilizer".format(LOW_FERT_KG))
    say("  4. Yield z-score < -1.5 -> Low-yield record")
    say("  5. Yield z-score > 2    -> Unusually high (verify data)")
    say("  Status: 2+ problems = Critical, 1 problem = Warning, else Normal")
    say()
    say("Records by status:")
    say(df["status"].value_counts().to_string())
    say()
    say("Sample of Critical records:")
    critical = df[df["status"] == "Critical"]
    if len(critical) > 0:
        say(critical[["district", "year", "crop", "flags"]].head(5).to_string(index=False))
    else:
        say("  none")

    # Task 5 (insights)
    section("TASK 5: KEY INSIGHTS")
    rain = df["rainfall_mm"].to_numpy()
    fert = df["fertilizer_kg"].to_numpy()
    temp = df["temperature_c"].to_numpy()
    z = df["yield_z"].to_numpy()
    corr_rain = np.corrcoef(rain, z)[0, 1]
    corr_fert = np.corrcoef(fert, z)[0, 1]
    corr_temp = np.corrcoef(temp, z)[0, 1]
    say("Insight 1 - Correlation of each factor with yield (same-crop comparison):")
    say("  rainfall {:+.2f}, fertilizer {:+.2f}, temperature {:+.2f}".format(
        corr_rain, corr_fert, corr_temp))

    df["fert_level"] = pd.cut(df["fertilizer_kg"], bins=[0, 60, 110, 1000],
                              labels=["Low (<60 kg)", "Medium (60-110 kg)", "High (>110 kg)"])
    fert_group = df.groupby("fert_level", observed=True)["yield_vs_avg_pct"].mean().round(1)
    say()
    say("Insight 2 - Yield vs crop average by fertilizer level:")
    for level, value in fert_group.items():
        say("  {:<20} {:+.1f}%".format(str(level), value))

    dist = df.groupby("district")["yield_vs_avg_pct"].mean().sort_values(ascending=False)
    say()
    say("Insight 3 - Best district  : {} ({:+.1f}% vs crop average)".format(
        dist.index[0], dist.iloc[0]))
    say("            Weakest district: {} ({:+.1f}% vs crop average)".format(
        dist.index[-1], dist.iloc[-1]))

    drought = df["rainfall_mm"] < DROUGHT_MM
    say()
    if drought.any():
        say("Insight 4 - Records with rainfall < {} mm average {:+.1f}% vs crop average,".format(
            DROUGHT_MM, df.loc[drought, "yield_vs_avg_pct"].mean()))
        say("            while the rest average {:+.1f}%.".format(
            df.loc[~drought, "yield_vs_avg_pct"].mean()))
    else:
        say("Insight 4 - No drought-level rainfall records found.")

    problem_share = 100 * (df["status"] != "Normal").mean()
    say()
    say("Insight 5 - {:.1f}% of all records have at least one problem flag.".format(
        problem_share))

    # Recommendations
    section("RECOMMENDATIONS")
    say("1. Prioritise irrigation support in districts with the most drought flags.")
    drought_by_district = df[df["flags"].str.contains("Drought")].groupby("district").size()
    if len(drought_by_district) > 0:
        say("   Most drought-flagged district: {} ({} records)".format(
            drought_by_district.idxmax(), drought_by_district.max()))
    say("2. Encourage balanced fertilizer use where fertilizer is below {} kg.".format(
        LOW_FERT_KG))
    say("3. Promote heat-tolerant varieties and earlier sowing where temperature")
    say("   exceeds {} C.".format(HEAT_C))
    say("4. Visit 'Critical' records first; they have two or more risk factors.")

    # Task 6
    section("TASK 6: AI EXTENSION")
    say("Proposal: use the cleaned dataset to train a machine learning model.")
    say("  Features : rainfall, fertilizer, temperature, area, year, crop type")
    say("  Target   : yield_per_acre")
    say("  Future   : add soil type, canal water availability, satellite NDVI and")
    say("             try Random Forest / Gradient Boosting for better accuracy.")
    say("  Use case : a farmer app that predicts expected yield and warns before")
    say("             the season starts.")
    result = train_model(df)
    say()
    if result is None:
        say("scikit-learn is not installed, so the demo model was skipped.")
        say("(In Colab it is installed already, or run: pip install scikit-learn)")
    else:
        say("Demo model: Linear Regression ({} train / {} test rows)".format(
            result["n_train"], result["n_test"]))
        say("  R2 score = {:.3f}, Mean absolute error = {:.3f} t/acre".format(
            result["r2"], result["mae"]))
        say("  Example prediction: Wheat, 350 mm rain, 100 kg fertilizer, 28 C,")
        say("  15,000 acres, year 2025 -> {:.2f} t/acre".format(
            result["sample_prediction"]))

    # Save outputs
    df = df.drop(columns=["fert_level"])
    df.to_csv(CLEAN_FILE, index=False)
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
    print()
    print("Saved:", RAW_FILE, "|", CLEAN_FILE, "|", REPORT_FILE)


if __name__ == "__main__":
    main()
