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
        f"Could not find '{filename}'. Make sure your download scripts finished running without errors."
    )

# 1. Automatically locate both CSV files
wb_path = find_file("world_bank_65_indicators_193_UN_2013_2017.csv")
undp_path = find_file("undp_hdi_193_UN_2013_2017.csv")

wb_df = pd.read_csv(wb_path)
undp_df = pd.read_csv(undp_path)

# 2. Calculate the 5-year average (2013–2017) for each World Bank indicator per country
wb_avg = (
    wb_df.drop(columns=["Year"])
    .groupby("Country_Code", as_index=False)
    .mean(numeric_only=True)
)

# 3. Calculate the 5-year average HDI (and other UNDP metrics) per country
undp_avg = (
    undp_df.drop(columns=["Year"])
    .groupby(["Country_Code", "Country_Name"], as_index=False)
    .mean(numeric_only=True)
)

# 4. Merge both 5-year average tables on Country_Code
merged_avg = pd.merge(undp_avg, wb_avg, on="Country_Code", how="outer")

# 5. Save directly inside your 'project da' folder
output_csv = r"C:\Users\oumed\Downloads\project da\averaged_wb_undp_193_UN_2013_2017.csv"
merged_avg.to_csv(output_csv, index=False)

print(f"Done! Saved {merged_avg.shape[0]} countries and {merged_avg.shape[1]} columns to '{output_csv}'.")
