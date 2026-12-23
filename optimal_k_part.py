import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram

# ---------------------------------------------------------
# 1. From-scratch Silhouette Coefficient (Euclidean Distance)
# ---------------------------------------------------------
def compute_silhouette_score(X, labels):
    """
    Computes the mean Silhouette Coefficient across all samples using Euclidean distance.
    s(i) = (b(i) - a(i)) / max(a(i), b(i))
    """
    n_samples = X.shape[0]
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(unique_labels) >= n_samples:
        return -1.0

    diff = X[:, np.newaxis, :] - X[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff ** 2, axis=2))

    sil_scores = np.zeros(n_samples, dtype=float)

    for i in range(n_samples):
        own_cluster = labels[i]
        own_mask = (labels == own_cluster)
        own_count = np.sum(own_mask)

        if own_count > 1:
            a_i = np.sum(dist_matrix[i, own_mask]) / (own_count - 1)
        else:
            sil_scores[i] = 0.0
            continue

        b_i = np.inf
        for other_cluster in unique_labels:
            if other_cluster == own_cluster:
                continue
            other_mask = (labels == other_cluster)
            mean_other_dist = np.mean(dist_matrix[i, other_mask])
            if mean_other_dist < b_i:
                b_i = mean_other_dist

        sil_scores[i] = (b_i - a_i) / max(a_i, b_i)

    return float(np.mean(sil_scores))


# ---------------------------------------------------------
# 2. Elbow Point Detector (NumPy 2.x Compatible)
# ---------------------------------------------------------
def find_elbow_point(k_vals, sse_vals):
    """
    Identifies the elbow K as the point with the maximum perpendicular distance
    to the straight line connecting the first (K=2) and last (K=10) points.
    """
    k_arr = np.asarray(k_vals, dtype=float)
    sse_arr = np.asarray(sse_vals, dtype=float)

    k_norm = (k_arr - k_arr.min()) / (k_arr.max() - k_arr.min())
    sse_norm = (sse_arr - sse_arr.min()) / (sse_arr.max() - sse_arr.min() + 1e-12)

    x1, y1 = k_norm[0], sse_norm[0]
    x2, y2 = k_norm[-1], sse_norm[-1]
    dx = x2 - x1
    dy = y2 - y1
    line_len = np.hypot(dx, dy)

    distances = [abs(dx * (y1 - y) - (x1 - x) * dy) / line_len for x, y in zip(k_norm, sse_norm)]
    best_idx = int(np.argmax(distances))
    return int(k_arr[best_idx])


# ---------------------------------------------------------
# 3. Ward Hierarchical Clustering & Largest Merge Gap
# ---------------------------------------------------------
def find_ward_optimal_k(Z, max_k_search=10):
    """
    Finds optimal K from Ward linkage matrix Z by locating the largest distance gap
    between successive merges: gap_m = Z[m+1, 2] - Z[m, 2].
    """
    n_samples = Z.shape[0] + 1
    merge_heights = Z[:, 2]

    best_gap = -1.0
    best_k = 2
    cut_height = merge_heights[-1]

    for k in range(2, max_k_search + 1):
        idx_lower = n_samples - k - 1
        idx_upper = n_samples - k
        if idx_lower < 0 or idx_upper >= len(merge_heights):
            continue
        gap = merge_heights[idx_upper] - merge_heights[idx_lower]
        if gap > best_gap:
            best_gap = gap
            best_k = k
            cut_height = (merge_heights[idx_lower] + merge_heights[idx_upper]) / 2.0

    return best_k, best_gap, cut_height


# ---------------------------------------------------------
# 4. Main Analysis & Plotting Pipeline across E1..E4
# ---------------------------------------------------------
if __name__ == "__main__":
    data_dir = r"C:\Users\oumed\Downloads\project da"
    results_dir = os.path.join(data_dir, "experiment_results")
    plots_dir = os.path.join(results_dir, "part_d_plots")
    os.makedirs(plots_dir, exist_ok=True)

    sse_summary_path = os.path.join(results_dir, "all_experiments_SSE_summary.csv")
    if not os.path.exists(sse_summary_path):
        raise FileNotFoundError(
            f"Could not find '{sse_summary_path}'. Please run 'run_experiments.py' (Part C) first!"
        )

    sse_summary_df = pd.read_csv(sse_summary_path)

    experiments = {
        "E1": ("E1_gni_per_capita.csv", "E1_clusters_K2_to_K10.csv"),
        "E2": ("E2_top15_spearman_hdi.csv", "E2_clusters_K2_to_K10.csv"),
        "E3": ("E3_curated_6_themes.csv", "E3_clusters_K2_to_K10.csv"),
        "E4": ("E4_all_passing_indicators.csv", "E4_clusters_K2_to_K10.csv")
    }

    meta_cols = ["Country_Code", "Country_Name", "UNDP_HDI", "HDI_Category"]
    k_values = list(range(2, 11))

    part_d_records = []
    optimal_summary = []

    for exp_name, (feat_file, cluster_file) in experiments.items():
        feat_path = os.path.join(data_dir, feat_file)
        clust_path = os.path.join(results_dir, cluster_file)

        if not os.path.exists(feat_path) or not os.path.exists(clust_path):
            print(f"[{exp_name}] Missing files, skipping...")
            continue

        df_feat = pd.read_csv(feat_path)
        df_clust = pd.read_csv(clust_path)

        feature_cols = [c for c in df_feat.columns if c not in meta_cols]
        X = df_feat[feature_cols].to_numpy(dtype=float)

        # Retrieve SSE values from Part C
        exp_sse_df = sse_summary_df[sse_summary_df["Experiment"] == exp_name].sort_values("K")
        sse_vals = exp_sse_df["Lowest_SSE"].tolist()

        # Method 1: Elbow point
        elbow_k = find_elbow_point(k_values, sse_vals)

        # Method 2: Silhouette coefficient for every K
        sil_vals = []
        for k in k_values:
            labels_k = df_clust[f"Cluster_K{k}"].to_numpy(dtype=int)
            sil_k = compute_silhouette_score(X, labels_k)
            sil_vals.append(sil_k)
            part_d_records.append({
                "Experiment": exp_name,
                "K": k,
                "Lowest_SSE": sse_vals[k - 2],
                "Silhouette_Score": round(sil_k, 4)
            })

        best_sil_idx = int(np.argmax(sil_vals))
        sil_k_best = k_values[best_sil_idx]
        sil_score_best = sil_vals[best_sil_idx]

        # Method 3: Ward hierarchical clustering & largest merge gap
        Z = linkage(X, method="ward", metric="euclidean")
        ward_k, ward_gap, ward_cut_height = find_ward_optimal_k(Z, max_k_search=10)

        optimal_summary.append({
            "Experiment": exp_name,
            "Num_Features": X.shape[1],
            "Elbow_K": elbow_k,
            "Silhouette_Best_K": sil_k_best,
            "Best_Silhouette_Score": round(sil_score_best, 4),
            "Ward_Dendrogram_K": ward_k,
            "Ward_Max_Merge_Gap": round(ward_gap, 4)
        })

        # Print detailed terminal report
        print(f"\n==============================================================")
        print(f" PART D RESULTS — EXPERIMENT {exp_name} ({X.shape[1]} features)")
        print(f"==============================================================")
        print(f"{'K':>3} | {'Lowest SSE':>12} | {'Avg Silhouette Score':>20}")
        print("-" * 42)
        for k, sse, sil in zip(k_values, sse_vals, sil_vals):
            marker = "  <-- Best Silhouette" if k == sil_k_best else ""
            print(f"{k:>3} | {sse:>12.4f} | {sil:>20.4f}{marker}")

        print("-" * 42)
        print(f"1. Elbow Method Optimal K        : K = {elbow_k}")
        print(f"2. Silhouette Coefficient Best K : K = {sil_k_best} (score = {sil_score_best:.4f})")
        print(f"3. Ward Dendrogram Optimal K     : K = {ward_k} (max gap = {ward_gap:.4f})")

        # ---------------------------------------------------------
        # Generate 3-Panel Diagnostic Figure (Elbow, Silhouette, Ward)
        # ---------------------------------------------------------
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
        fig.suptitle(f"Optimal Number of Clusters (K) — Experiment {exp_name}", fontsize=14, fontweight="bold")

        # Panel 1: Elbow Method
        ax1 = axes[0]
        ax1.plot(k_values, sse_vals, marker="o", linewidth=2, color="#1f77b4")
        ax1.axvline(elbow_k, color="#d62728", linestyle="--", linewidth=1.8, label=f"Elbow Point (K={elbow_k})")
        ax1.scatter([elbow_k], [sse_vals[elbow_k - 2]], color="#d62728", s=90, zorder=5)
        ax1.set_title("1. Elbow Method (SSE vs. K)", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Number of Clusters (K)")
        ax1.set_ylabel("Sum of Squared Errors (SSE)")
        ax1.set_xticks(k_values)
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend()

        # Panel 2: Silhouette Coefficient
        ax2 = axes[1]
        ax2.plot(k_values, sil_vals, marker="s", linewidth=2, color="#2ca02c")
        ax2.axvline(sil_k_best, color="#d62728", linestyle="--", linewidth=1.8, label=f"Best Silhouette (K={sil_k_best})")
        ax2.scatter([sil_k_best], [sil_score_best], color="#d62728", s=90, zorder=5)
        ax2.set_title("2. Average Silhouette Score vs. K", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Number of Clusters (K)")
        ax2.set_ylabel("Average Silhouette Coefficient")
        ax2.set_xticks(k_values)
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.legend()

        # Panel 3: Ward Hierarchical Dendrogram
        ax3 = axes[2]
        dendrogram(
            Z,
            truncate_mode="lastp",
            p=25,
            leaf_rotation=90,
            leaf_font_size=8,
            show_contracted=True,
            color_threshold=ward_cut_height,
            ax=ax3
        )
        ax3.axhline(
            ward_cut_height,
            color="#d62728",
            linestyle="--",
            linewidth=1.8,
            label=f"Largest Merge Gap -> K={ward_k}"
        )
        ax3.set_title("3. Ward Hierarchical Dendrogram", fontsize=11, fontweight="bold")
        ax3.set_xlabel("Cluster / Country Count (Truncated Top 25)")
        ax3.set_ylabel("Ward Linkage Distance (Euclidean)")
ax3.legend(loc="upper right")
plt.tight_layout(rect=[0, 0, 1, 0.94])
plot_file = os.path.join(plots_dir, f"{exp_name}_optimal_K_analysis.png")
plt.savefig(plot_file, dpi=300)
plt.close(fig)
# Save CSV summaries
metrics_df = pd.DataFrame(part_d_records)
metrics_df.to_csv(os.path.join(results_dir, "part_d_sse_and_silhouette_by_K.csv"), index=False)
opt_df = pd.DataFrame(optimal_summary)
opt_out = os.path.join(results_dir, "part_d_optimal_K_summary.csv")
opt_df.to_csv(opt_out, index=False)
print("\n==============================================================")
print(" OVERALL PART D SUMMARY ACROSS ALL EXPERIMENTS")
print("==============================================================")
print(opt_df.to_string(index=False))
print(f"\nSaved summary tables to: {results_dir}")
print(f"Saved high-resolution 3-panel plots to: {plots_dir}")