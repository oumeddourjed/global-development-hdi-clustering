import os
from math import comb
import numpy as np
import pandas as pd

# ---------------------------------------------------------
# 1. Evaluation Metrics (Purity, Entropy, NMI, ARI)
# ---------------------------------------------------------
HDI_TIER_ORDER = [
    "Low Human Development",
    "Medium Human Development",
    "High Human Development",
    "Very High Human Development"
]
TIER_TO_RANK = {tier: idx for idx, tier in enumerate(HDI_TIER_ORDER)}


def compute_clustering_metrics(true_labels, cluster_labels):
    """
    Computes Contingency Matrix, Purity, Baseline Purity, Per-Cluster Entropy,
    Weighted Entropy, NMI, and ARI from scratch.
    """
    true_arr = np.asarray(true_labels)
    clust_arr = np.asarray(cluster_labels)
    N = len(true_arr)

    unique_true = [t for t in HDI_TIER_ORDER if t in set(true_arr)]
    unique_clust = sorted(np.unique(clust_arr))

    # Contingency matrix: rows = true HDI tiers, cols = clusters
    cont = np.zeros((len(unique_true), len(unique_clust)), dtype=int)
    for i, t in enumerate(unique_true):
        for j, c in enumerate(unique_clust):
            cont[i, j] = np.sum((true_arr == t) & (clust_arr == c))

    row_sums = cont.sum(axis=1)
    col_sums = cont.sum(axis=0)

    # 1. Purity & Baseline Purity
    purity = float(np.sum(np.max(cont, axis=0)) / N)
    baseline_purity = float(np.max(row_sums) / N)

    # 2. Per-cluster entropy & Weighted average entropy (log base 2)
    cluster_entropies = {}
    weighted_entropy = 0.0
    for j, c in enumerate(unique_clust):
        n_j = col_sums[j]
        if n_j == 0:
            cluster_entropies[c] = 0.0
            continue
        probs = cont[:, j] / n_j
        probs = probs[probs > 0]
        h_j = float(-np.sum(probs * np.log2(probs)))
        cluster_entropies[c] = h_j
        weighted_entropy += (n_j / N) * h_j

    # 3. Normalized Mutual Information (NMI)
    p_true = row_sums / N
    p_true = p_true[p_true > 0]
    h_true = float(-np.sum(p_true * np.log2(p_true)))

    p_clust = col_sums / N
    p_clust = p_clust[p_clust > 0]
    h_clust = float(-np.sum(p_clust * np.log2(p_clust)))

    mi = 0.0
    for i in range(len(unique_true)):
        for j in range(len(unique_clust)):
            if cont[i, j] > 0:
                p_ij = cont[i, j] / N
                mi += p_ij * np.log2(p_ij / ((row_sums[i] / N) * (col_sums[j] / N)))

    denom_nmi = np.sqrt(h_true * h_clust)
    nmi = float(mi / denom_nmi) if denom_nmi > 0 else 0.0

    # 4. Adjusted Rand Index (ARI)
    sum_comb_ij = sum(comb(int(n_ij), 2) for n_ij in cont.flatten())
    sum_comb_i = sum(comb(int(n_i), 2) for n_i in row_sums)
    sum_comb_j = sum(comb(int(n_j), 2) for n_j in col_sums)
    total_comb = comb(N, 2)

    expected_index = (sum_comb_i * sum_comb_j) / total_comb
    max_index = 0.5 * (sum_comb_i + sum_comb_j)
    denom_ari = max_index - expected_index
    ari = float((sum_comb_ij - expected_index) / denom_ari) if denom_ari != 0 else 0.0

    cont_df = pd.DataFrame(
        cont,
        index=unique_true,
        columns=[f"Cluster_{c}" for c in unique_clust]
    )

    return {
        "contingency_df": cont_df,
        "purity": purity,
        "baseline_purity": baseline_purity,
        "cluster_entropies": cluster_entropies,
        "weighted_entropy": float(weighted_entropy),
        "nmi": nmi,
        "ari": ari
    }


# ---------------------------------------------------------
# 2. Permutation Test (B >= 1,000 random shuffles)
# ---------------------------------------------------------
def run_permutation_test(true_labels, cluster_labels, obs_metrics, n_permutations=2000, seed=42):
    rng = np.random.default_rng(seed)
    true_arr = np.asarray(true_labels)
    clust_arr = np.asarray(cluster_labels)

    perm_purities = np.zeros(n_permutations)
    perm_nmis = np.zeros(n_permutations)
    perm_aris = np.zeros(n_permutations)

    for b in range(n_permutations):
        shuffled_clust = rng.permutation(clust_arr)
        res = compute_clustering_metrics(true_arr, shuffled_clust)
        perm_purities[b] = res["purity"]
        perm_nmis[b] = res["nmi"]
        perm_aris[b] = res["ari"]

    p_purity = (1 + np.sum(perm_purities >= obs_metrics["purity"])) / (n_permutations + 1)
    p_nmi = (1 + np.sum(perm_nmis >= obs_metrics["nmi"])) / (n_permutations + 1)
    p_ari = (1 + np.sum(perm_aris >= obs_metrics["ari"])) / (n_permutations + 1)

    return {
        "perm_purity_mean": float(np.mean(perm_purities)),
        "p_val_purity": float(p_purity),
        "perm_nmi_mean": float(np.mean(perm_nmis)),
        "p_val_nmi": float(p_nmi),
        "perm_ari_mean": float(np.mean(perm_aris)),
        "p_val_ari": float(p_ari)
    }


# ---------------------------------------------------------
# 3. Identify Countries >= 2 HDI Tiers Away from Cluster Majority
# ---------------------------------------------------------
def find_tier_outliers(df_eval, cluster_col):
    """
    Finds each cluster's majority (modal) HDI tier and flags countries
    whose true HDI tier is at least 2 tiers away from their cluster's majority tier.
    """
    df_work = df_eval.copy()
    df_work["True_Rank"] = df_work["HDI_Category"].map(TIER_TO_RANK)

    # Determine majority HDI tier for each cluster
    cluster_majority = {}
    for cid, group in df_work.groupby(cluster_col):
        mode_tier = group["HDI_Category"].mode().iloc[0]
        cluster_majority[cid] = mode_tier

    df_work["Cluster_Majority_Tier"] = df_work[cluster_col].map(cluster_majority)
    df_work["Cluster_Majority_Rank"] = df_work["Cluster_Majority_Tier"].map(TIER_TO_RANK)
    df_work["Tier_Distance"] = (df_work["True_Rank"] - df_work["Cluster_Majority_Rank"]).abs()

    outliers = df_work[df_work["Tier_Distance"] >= 2].sort_values(
        by=["Tier_Distance", "UNDP_HDI"], ascending=[False, False]
    )
    return outliers[[
        "Country_Code",
        "Country_Name",
        "UNDP_HDI",
        "HDI_Category",
        cluster_col,
        "Cluster_Majority_Tier",
        "Tier_Distance"
    ]]


# ---------------------------------------------------------
# 4. Main Part E Pipeline across E1..E4 (K=4 and Optimal K)
# ---------------------------------------------------------
if __name__ == "__main__":
    results_dir = r"C:\Users\oumed\Downloads\project da\experiment_results"
    part_e_dir = os.path.join(results_dir, "part_e_evaluation")
    os.makedirs(part_e_dir, exist_ok=True)

    opt_table_path = os.path.join(results_dir, "part_d_final_selected_K_table.csv")
    if not os.path.exists(opt_table_path):
        raise FileNotFoundError(
            f"Could not find '{opt_table_path}'. Run 'select_optimal_k.py' (Part D) first!"
        )

    opt_df = pd.read_csv(opt_table_path)
    optimal_k_map = dict(zip(opt_df["Experiment"], opt_df["Selected K"]))

    experiments = ["E1", "E2", "E3", "E4"]
    N_PERMUTATIONS = 2000

    summary_rows = []
    all_outliers = []

    for exp_name in experiments:
        clust_path = os.path.join(results_dir, f"{exp_name}_clusters_K2_to_K10.csv")
        if not os.path.exists(clust_path):
            print(f"[{exp_name}] Missing {clust_path}, skipping...")
            continue

        df_clust = pd.read_csv(clust_path)
        # Keep only countries with valid official HDI categories (excludes any missing HDI if un-dropped)
        df_valid = df_clust[df_clust["HDI_Category"].isin(HDI_TIER_ORDER)].copy()

        opt_k = int(optimal_k_map[exp_name])
        k_cases = [("K=4 (Fixed)", 4), (f"K={opt_k} (Part D Optimal)", opt_k)]

        # Avoid duplicate evaluation if Part D optimal K happens to be 4
        seen_k = set()

        for case_label, k_val in k_cases:
            if k_val in seen_k:
                continue
            seen_k.add(k_val)

            cluster_col = f"Cluster_K{k_val}"
            y_true = df_valid["HDI_Category"].values
            y_pred = df_valid[cluster_col].values

            # Compute metrics & permutation test
            metrics = compute_clustering_metrics(y_true, y_pred)
            perm = run_permutation_test(y_true, y_pred, metrics, n_permutations=N_PERMUTATIONS, seed=42)
            outliers_df = find_tier_outliers(df_valid, cluster_col)

            # Save contingency table
            cont_file = os.path.join(part_e_dir, f"{exp_name}_K{k_val}_contingency.csv")
            metrics["contingency_df"].to_csv(cont_file)

            # Tag and collect outlier countries
            if not outliers_df.empty:
                outliers_copy = outliers_df.copy()
                outliers_copy.insert(0, "Experiment", exp_name)
                outliers_copy.insert(1, "K_Setting", case_label)
                outliers_copy.rename(columns={cluster_col: "Assigned_Cluster"}, inplace=True)
                all_outliers.append(outliers_copy)

            # Print full console report
            print("\n" + "=" * 78)
            print(f" PART E EVALUATION — {exp_name} | {case_label} (N = {len(df_valid)} countries)")
            print("=" * 78)
            print("\n1. Contingency Table (Rows = Official HDI Tier, Columns = Cluster ID):")
            print(metrics["contingency_df"].to_string())

            print("\n2. Per-Cluster Entropy (bits):")
            for cid, ent in metrics["cluster_entropies"].items():
                n_c = int((y_pred == cid).sum())
                print(f"   Cluster_{cid} (n={n_c:3d}): Entropy = {ent:.4f}")

            print("\n3. Summary Alignment Metrics & Permutation Test (2,000 shuffles):")
            print(f"   Baseline Purity (1 cluster) : {metrics['baseline_purity']:.4f} ({metrics['baseline_purity']*100:.2f}%)")
            print(f"   Observed Purity             : {metrics['purity']:.4f} ({metrics['purity']*100:.2f}%)  "
                  f"[Perm Mean = {perm['perm_purity_mean']:.4f}, p = {perm['p_val_purity']:.5f}]")
            print(f"   Weighted Average Entropy    : {metrics['weighted_entropy']:.4f} bits")
            print(f"   Normalised Mutual Info (NMI): {metrics['nmi']:.4f}  "
                  f"[Perm Mean = {perm['perm_nmi_mean']:.4f}, p = {perm['p_val_nmi']:.5f}]")
            print(f"   Adjusted Rand Index (ARI)   : {metrics['ari']:.4f}  "
                  f"[Perm Mean = {perm['perm_ari_mean']:.4f}, p = {perm['p_val_ari']:.5f}]")
            print(f"\n4. Countries >= 2 HDI Tiers Away from Cluster Majority ({len(outliers_df)} found):")
            if outliers_df.empty:
                print("   None! All countries are within 1 tier of their cluster's majority tier.")
            else:
                print(outliers_df.to_string(index=False))

            summary_rows.append({
                "Experiment": exp_name,
                "Case": case_label,
                "K": k_val,
                "Baseline_Purity": round(metrics["baseline_purity"], 4),
                "Purity": round(metrics["purity"], 4),
                "Perm_p_Purity": round(perm["p_val_purity"], 5),
                "Weighted_Entropy": round(metrics["weighted_entropy"], 4),
                "NMI": round(metrics["nmi"], 4),
                "Perm_p_NMI": round(perm["p_val_nmi"], 5),
                "ARI": round(metrics["ari"], 4),
                "Perm_p_ARI": round(perm["p_val_ari"], 5),
                "Outliers_Ge_2_Tiers": len(outliers_df)
            })

    # Save master comparison table & complete outlier list
    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(part_e_dir, "part_e_master_comparison_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    if all_outliers:
        outliers_master = pd.concat(all_outliers, ignore_index=True)
        outliers_path = os.path.join(part_e_dir, "part_e_tier_outliers_ge2.csv")
        outliers_master.to_csv(outliers_path, index=False)

    print("\n" + "=" * 78)
    print(" MASTER PART E COMPARISON TABLE (ALL EXPERIMENTS)")
    print("=" * 78)
    print(summary_df.to_string(index=False))
    print(f"\nAll tables and outlier reports saved to:\n  {part_e_dir}")