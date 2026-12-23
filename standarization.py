import glob
import os
import numpy as np
import pandas as pd

def find_file(pattern):
    search_roots = [
        r"C:\Users\oumed\Downloads",
        r"C:\Users\oumed\AppData\Local\Programs\Microsoft VS Code"
    ]
    for root in search_roots:
        matches = glob.glob(os.path.join(root, "**", pattern), recursive=True)
        if matches:
            return matches[0]
    return None

output_dir = r"C:\Users\oumed\Downloads\project da"
os.makedirs(output_dir, exist_ok=True)
log_csv = os.path.join(output_dir, "log_transformed_wb_undp_193_UN_2013_2017.csv")

# 1. Load the log-transformed dataset if it exists; otherwise build it from raw files
if os.path.exists(log_csv):
    print(f"Loading existing log-transformed dataset: {log_csv}")
    df = pd.read_csv(log_csv)
else:
    print("Building dataset from raw World Bank and UNDP CSVs...")
    wb_path = find_file("world_bank_65_indicators*.csv")
    undp_path = find_file("undp_hdi*.csv")
    if not wb_path or not undp_path:
        raise FileNotFoundError("Could not find raw World Bank or UNDP CSVs in Downloads.")

    wb_avg = pd.read_csv(wb_path).drop(columns=["Year"], errors="ignore").groupby("Country_Code", as_index=False).mean(numeric_only=True)
    undp_avg = pd.read_csv(undp_path).drop(columns=["Year"], errors="ignore").groupby(["Country_Code", "Country_Name"], as_index=False).mean(numeric_only=True)
    df = pd.merge(undp_avg, wb_avg, on="Country_Code", how="outer")

    def classify_hdi(hdi):
        if pd.isna(hdi): return "Unclassified (Missing HDI)"
        elif hdi >= 0.800: return "Very High Human Development"
        elif hdi >= 0.700: return "High Human Development"
        elif hdi >= 0.550: return "Medium Human Development"
        else: return "Low Human Development"

    df.insert(df.columns.get_loc("UNDP_HDI") + 1, "HDI_Category", df["UNDP_HDI"].apply(classify_hdi))

    protected = ["Country_Code", "Country_Name", "UNDP_HDI", "HDI_Category"]
    ind_cols = [c for c in df.columns if c not in protected]
    missing_pct = df[ind_cols].isna().mean() * 100
    keep_cols = missing_pct[missing_pct <= 20].index.tolist()
    df = df[protected + keep_cols].copy()

    num_cols = ["UNDP_HDI"] + keep_cols
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    df["HDI_Category"] = df["UNDP_HDI"].apply(classify_hdi)

    skewness = df[keep_cols].skew()
    for col in skewness[skewness.abs() > 1.0].index:
        df[col] = np.sign(df[col]) * np.log1p(np.abs(df[col]))

# 2. Identify all indicator columns to standardize (keep metadata & target HDI unscaled)
exclude_cols = ["Country_Code", "Country_Name", "UNDP_HDI", "HDI_Category"]
indicator_cols = [col for col in df.columns if col not in exclude_cols]

# 3. Standardize: Z-score normalization (mean = 0, standard deviation = 1)
# Using ddof=0 matches scikit-learn's StandardScaler exactly
df_standardized = df.copy()
means = df_standardized[indicator_cols].mean()
stds = df_standardized[indicator_cols].std(ddof=0)

df_standardized[indicator_cols] = (df_standardized[indicator_cols] - means) / stds

# 4. Verify that mean ≈ 0 and std ≈ 1 across all indicators
max_mean_err = df_standardized[indicator_cols].mean().abs().max()
max_std_err = (df_standardized[indicator_cols].std(ddof=0) - 1.0).abs().max()

# 5. Save the standardized dataset
standardized_csv = os.path.join(output_dir, "standardized_wb_undp_193_UN_2013_2017.csv")
df_standardized.to_csv(standardized_csv, index=False)

print(f"\nStandardized {len(indicator_cols)} indicators successfully!")
print(f"Verification -> Max |mean|: {max_mean_err:.2e} | Max |std - 1|: {max_std_err:.2e}")
print(f"Saved final standardized dataset ({df_standardized.shape[0]} rows, {df_standardized.shape[1]} columns) to:\n{standardized_csv}")
