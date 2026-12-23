import pandas as pd

# 1. Load the merged & classified dataset
data_path = r"C:\Users\oumed\Downloads\project da\averaged_classified_wb_undp_193_UN_2013_2017.csv"
df = pd.read_csv(data_path)

# 2. Exclude non-indicator metadata columns
meta_cols = ["Country_Code", "Country_Name", "HDI_Category"]
indicator_cols = [col for col in df.columns if col not in meta_cols]

# 3. Calculate missing count and missing percentage for every indicator
total_countries = len(df)
missing_counts = df[indicator_cols].isna().sum()
missing_percentages = (missing_counts / total_countries) * 100

missing_report = pd.DataFrame({
    "Indicator": indicator_cols,
    "Missing_Countries": missing_counts.values,
    "Available_Countries": total_countries - missing_counts.values,
    "Missing_Percentage": missing_percentages.round(2).values
}).sort_values(by="Missing_Percentage", ascending=False).reset_index(drop=True)

# 4. Print the full missingness summary in the terminal
pd.set_option("display.max_rows", None)
print(f"Missing Value Report (Total Countries = {total_countries}):\n")
print(missing_report.to_string(index=False))

# 5. Save the report to CSV
output_report = r"C:\Users\oumed\Downloads\project da\missing_values_report_2013_2017.csv"
missing_report.to_csv(output_report, index=False)

print(f"\nSaved missing value report to '{output_report}'.")
