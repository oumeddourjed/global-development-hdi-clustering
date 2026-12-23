import glob
import os
import pandas as pd

def find_file(filename):
    search_roots = [
        r"C:\Users\oumed\Downloads",
        r"C:\Users\oumed\AppData\Local\Programs\Microsoft VS Code"
    ]
    for root in search_roots:
        matches = glob.glob(os.path.join(root, "**", filename), recursive=True)
        if matches:
            print(f"Found: {matches[0]}")
            return matches[0]
    raise FileNotFoundError(
        f"Could not find '{filename}'. Check the exact filename inside your 'project da' folder."
    )

# 1. Locate and load both CSVs
wb_path = find_file("world_bank_65_indicators_193_UN_2013_2017.csv")
undp_path = find_file("undp_hdi_193_UN_2013_2017.csv")

wb_df = pd.read_csv(wb_path)
undp_df = pd.read_csv(undp_path)

# 2. Calculate 5-year averages (2013–2017)
wb_avg = (
    wb_df.drop(columns=["Year"])
    .groupby("Country_Code", as_index=False)
    .mean(numeric_only=True)
)

undp_avg = (
    undp_df.drop(columns=["Year"])
    .groupby(["Country_Code", "Country_Name"], as_index=False)
    .mean(numeric_only=True)
)

# 3. Merge datasets
merged_avg = pd.merge(undp_avg, wb_avg, on="Country_Code", how="outer")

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

# Insert the classification column right after UNDP_HDI
hdi_idx = merged_avg.columns.get_loc("UNDP_HDI") + 1
merged_avg.insert(hdi_idx, "HDI_Category", merged_avg["UNDP_HDI"].apply(classify_hdi))

# 5. Save the final classified dataset
output_csv = r"C:\Users\oumed\Downloads\project da\averaged_classified_wb_undp_193_UN_2013_2017.csv"
merged_avg.to_csv(output_csv, index=False)

# Print category breakdown
print("\nCountry count per category:")
print(merged_avg["HDI_Category"].value_counts())
print(f"\nSaved to '{output_csv}'.")
