import glob
import os
import pandas as pd

def find_file(pattern):
    search_roots = [
        r"C:\Users\oumed\Downloads",
        r"C:\Users\oumed\AppData\Local\Programs\Microsoft VS Code"
    ]
    for root in search_roots:
        matches = glob.glob(os.path.join(root, "**", pattern), recursive=True)
        if matches:
            print(f"Found: {matches[0]}")
            return matches[0]
    raise FileNotFoundError(
        f"Could not find any file matching '{pattern}'. Make sure your raw World Bank and UNDP CSVs exist on your PC."
    )

# 1. Locate raw World Bank and UNDP CSVs automatically
wb_path = find_file("world_bank_65_indicators*.csv")
undp_path = find_file("undp_hdi*.csv")

wb_df = pd.read_csv(wb_path)
undp_df = pd.read_csv(undp_path)

# 2. Calculate 5-year averages (2013–2017)
wb_avg = (
    wb_df.drop(columns=["Year"], errors="ignore")
    .groupby("Country_Code", as_index=False)
    .mean(numeric_only=True)
)

undp_avg = (
    undp_df.drop(columns=["Year"], errors="ignore")
    .groupby(["Country_Code", "Country_Name"], as_index=False)
    .mean(numeric_only=True)
)

# 3. Merge datasets
df = pd.merge(undp_avg, wb_avg, on="Country_Code", how="outer")

# 4. Classify into the 4 official UNDP HDI categories
def classify_hdi(hdi):
    if pd.isna(hdi):
        return "Unclassified (Missing HDI)"
    elif hdi >= 0.800:
        return "Very High Human Development"
    elif hdi >= 0.700:
        return "High Human Development"
    elif hdi >= 0.550:
        return "Medium Human Development"
    else:
        return "Low Human Development"

hdi_idx = df.columns.get_loc("UNDP_HDI") + 1
df.insert(hdi_idx, "HDI_Category", df["UNDP_HDI"].apply(classify_hdi))

# 5. Remove indicators with > 20% missing countries
protected_cols = ["Country_Code", "Country_Name", "UNDP_HDI", "HDI_Category"]
indicator_cols = [col for col in df.columns if col not in protected_cols]

missing_pct = df[indicator_cols].isna().mean() * 100
cols_to_drop = missing_pct[missing_pct > 20].index.tolist()
cols_to_keep = missing_pct[missing_pct <= 20].index.tolist()

df_cleaned = df[protected_cols + cols_to_keep].copy()

# 6. Replace remaining missing values with each indicator's median
numeric_cols = ["UNDP_HDI"] + cols_to_keep
missing_before = df_cleaned[numeric_cols].isna().sum().sum()

df_cleaned[numeric_cols] = df_cleaned[numeric_cols].fillna(df_cleaned[numeric_cols].median())
df_cleaned["HDI_Category"] = df_cleaned["UNDP_HDI"].apply(classify_hdi)

missing_after = df_cleaned[numeric_cols].isna().sum().sum()

# 7. Save final cleaned & imputed dataset
output_dir = r"C:\Users\oumed\Downloads\project da"
os.makedirs(output_dir, exist_ok=True)
final_csv = os.path.join(output_dir, "final_imputed_wb_undp_193_UN_2013_2017.csv")
df_cleaned.to_csv(final_csv, index=False)

print(f"\nDropped {len(cols_to_drop)} indicators (>20% missing), retained {len(cols_to_keep)} indicators.")
print(f"Missing values before median imputation: {missing_before} -> After: {missing_after}")
print(f"Saved complete dataset ({df_cleaned.shape[0]} rows, {df_cleaned.shape[1]} columns) to:\n{final_csv}")
