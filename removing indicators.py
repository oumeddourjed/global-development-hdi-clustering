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
        f"Could not find any file matching '{pattern}'. Check where your raw World Bank and UNDP CSVs are located."
    )

# 1. Locate raw World Bank and UNDP CSVs automatically (handles slight filename variations)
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

# Save intermediate averaged + classified file
os.makedirs(r"C:\Users\oumed\Downloads\project da", exist_ok=True)
avg_csv = r"C:\Users\oumed\Downloads\project da\averaged_classified_wb_undp_193_UN_2013_2017.csv"
df.to_csv(avg_csv, index=False)

# 5. Remove indicators with > 20% missing countries
protected_cols = ["Country_Code", "Country_Name", "UNDP_HDI", "HDI_Category"]
indicator_cols = [col for col in df.columns if col not in protected_cols]

missing_pct = df[indicator_cols].isna().mean() * 100
cols_to_drop = missing_pct[missing_pct > 20].index.tolist()
cols_to_keep = missing_pct[missing_pct <= 20].index.tolist()

df_cleaned = df[protected_cols + cols_to_keep].copy()

print(f"\nRemoved ({len(cols_to_drop)} indicators with > 20% missing):")
for col in cols_to_drop:
    print(f"  - {col} ({missing_pct[col]:.2f}% missing)")

print(f"\nRetained ({len(cols_to_keep)} indicators with <= 20% missing).")

# 6. Save cleaned dataset
cleaned_csv = r"C:\Users\oumed\Downloads\project da\cleaned_wb_undp_193_UN_2013_2017.csv"
df_cleaned.to_csv(cleaned_csv, index=False)

print(f"\nDone! Saved cleaned dataset ({df_cleaned.shape[0]} rows, {df_cleaned.shape[1]} columns) to:\n{cleaned_csv}")
