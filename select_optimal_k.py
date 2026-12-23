from collections import Counter
import os
import pandas as pd

results_dir = r"C:\Users\oumed\Downloads\project da\experiment_results"
opt_summary_path = os.path.join(results_dir, "part_d_optimal_K_summary.csv")

if not os.path.exists(opt_summary_path):
    raise FileNotFoundError(
        f"Could not find '{opt_summary_path}'. Please run 'optimal_k_part.py' first!"
    )

df_opt = pd.read_csv(opt_summary_path)

def choose_consensus_k(row):
    k_elbow = int(row["Elbow_K"])
    k_sil = int(row["Silhouette_Best_K"])
    k_ward = int(row["Ward_Dendrogram_K"])

    votes = [k_elbow, k_sil, k_ward]
    counts = Counter(votes)
    most_common_k, freq = counts.most_common(1)[0]

    # Rule 1: Choose the K supported by at least two methods
    if freq >= 2:
        agreeing = []
        if k_elbow == most_common_k: agreeing.append("Elbow")
        if k_sil == most_common_k:   agreeing.append("Silhouette")
        if k_ward == most_common_k:  agreeing.append("Ward")
        rule_used = f"Majority consensus ({' + '.join(agreeing)})"
        return pd.Series([most_common_k, rule_used])

    # Rule 2: If all three disagree, fall back to Silhouette result
    return pd.Series([k_sil, "All 3 disagreed -> Silhouette fallback"])

df_opt[["Chosen_K", "Selection_Rule"]] = df_opt.apply(choose_consensus_k, axis=1)

# Format clean comparison table
comparison_table = df_opt[[
    "Experiment",
    "Num_Features",
    "Elbow_K",
    "Silhouette_Best_K",
    "Ward_Dendrogram_K",
    "Chosen_K",
    "Selection_Rule"
]].copy()

comparison_table.columns = [
    "Experiment",
    "Features",
    "Elbow Method (K)",
    "Silhouette (K)",
    "Ward Dendrogram (K)",
    "Selected K",
    "Decision Basis"
]

print("==========================================================================================")
print("          OPTIMAL K COMPARISON & UNBIASED SELECTION TABLE (PART D)                        ")
print("==========================================================================================")
print(comparison_table.to_string(index=False))
print("==========================================================================================")

# Save final decision table for unbiased use in Part E
final_table_path = os.path.join(results_dir, "part_d_final_selected_K_table.csv")
comparison_table.to_csv(final_table_path, index=False)
print(f"\nSaved final comparison table to:\n  {final_table_path}")
