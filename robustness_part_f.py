import glob
import os
from math import comb
import numpy as np
import pandas as pd

# ---------------------------------------------------------
# 1. From-scratch Lloyd's K-Means & Evaluation Metrics
# ---------------------------------------------------------
class LloydKMeans:
    def __init__(self, n_clusters=4, max_iter=300, tol=1e-6, n_init=10, random_state=42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.random_state = random_state
        self.centroids_ = None
        self.labels_ = None
        self.inertia_ = np.inf

    @staticmethod
    def _euclidean_distance_matrix(X, centroids):
        diff = X[:, np.newaxis, :] - centroids[np.newaxis, :, :]
        return np.sqrt(np.sum(diff ** 2, axis=2))

    def _compute_sse(self, X, labels, centroids):
        total_sse = 0.0
        for j in range(self.n_clusters):
            pts = X[labels == j]
            if len(pts) > 0:
                total_sse += np.sum((pts - centroids[j]) ** 2)
        return float(total_sse)

    def _run_single(self, X, rng):
        n_samples = X.shape[0]
        indices = rng.choice(n_samples, size=self.n_clusters, replace=False)
        centroids = X[indices].copy()
        prev_sse = np.inf

        for _ in range(self.max_iter):
            distances = self._euclidean_distance_matrix(X, centroids)
            labels = np.argmin(distances, axis=1)

            new_centroids = np.zeros_like(centroids)
            for j in range(self.n_clusters):
                pts = X[labels == j]
                if len(pts) > 0:
                    new_centroids[j] = np.mean(pts, axis=0)
                else:
                    new_centroids[j] = X[rng.integers(0, n_samples)]

            sse = self._compute_sse(X, labels, new_centroids)
            shift = np.sqrt(np.sum((new_centroids - centroids) ** 2))
            centroids = new_centroids

            if abs(prev_sse - sse) <= self.tol and shift <= self.tol:
                return centroids, labels, sse
            prev_sse = sse

        return centroids, labels, prev_sse

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        best_sse = np.inf
        for run_idx in range(self.n_init):
            rng = np.random.default_rng(self.random_state + run_idx)
            centroids, labels, sse = self._run_single(X, rng)
            if sse < best_sse:
                best_sse = sse
                self.centroids_ = centroids
                self.labels_ = labels
                self.inertia_ = sse
        return self


HDI_TIER_ORDER = [
    "Low Human Development",
    "Medium Human Development",
    "High Human Development",
    "Very High Human Development"
]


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


def compute_purity_nmi_ari(true_labels, cluster_labels):
    true_arr = np.asarray(true_labels)
    clust_arr = np.asarray(cluster_labels)
    N = len(true_arr)

    unique_true = [t for t in HDI_TIER_ORDER if t in set(true_arr)]
    unique_clust = sorted(np.unique(clust_arr))

    cont = np.zeros((len(unique_true), len(unique_clust)), dtype=int)
    for i, t in enumerate(unique_true):
        for j, c in enumerate(unique_clust):
            cont[i, j] = np.sum((true_arr == t) & (clust_arr == c))

    row_sums = cont.sum(axis=1)
    col_sums = cont.sum(axis=0)

    # Purity
    purity = float(np.sum(np.max(cont, axis=0)) / N)

    # NMI
    p_true = row_sums[row_sums > 0] / N
    h_true = float(-np.sum(p_true * np.log2(p_true)))
    p_clust = col_sums[col_sums > 0] / N
    h_clust = float(-np.sum(p_clust * np.log2(p_clust)))

    mi = 0.0
    for i in range(len(unique_true)):
        for j in range(len(unique_clust)):
            if cont[i, j] > 0:
                p_ij = cont[i, j] / N
                mi += p_ij * np.log2(p_ij / ((row_sums[i] / N) * (col_sums[j] / N)))
    nmi = float(mi / np.sqrt(h_true * h_clust)) if (h_true * h_clust) > 0 else 0.0

    # ARI
    sum_comb_ij = sum(comb(int(n_ij), 2) for n_ij in cont.flatten())
    sum_comb_i = sum(comb(int(n_i), 2) for n_i in row_sums)
    sum_comb_j = sum(comb(int(n_j), 2) for n_j in col_sums)
    total_comb = comb(N, 2)
    expected = (sum_comb_i * sum_comb_j) / total_comb
    max_idx = 0.5 * (sum_comb_i + sum_comb_j)
    ari = float((sum_comb_ij - expected) / (max_idx - expected)) if (max_idx - expected) != 0 else 0.0

    return purity, nmi, ari


def find_raw_file(pattern):
    for root in [r"C:\Users\oumed\Downloads", r"C:\Users\oumed\AppData\Local\Programs\Microsoft VS Code"]:
        matches = glob.glob(os.path.join(root, "**", pattern), recursive=True)
        if matches:
            return matches[0]
    return None


# ---------------------------------------------------------
# 2. Main Part F Robustness Pipeline
# ---------------------------------------------------------
if __name__ == "__main__":
    data_dir = r"C:\Users\oumed\Downloads\project da"
    results_dir = os.path.join(data_dir, "experiment_results")
    part_f_dir = os.path.join(results_dir, "part_f_robustness")
    os.makedirs(part_f_dir, exist_ok=True)

    experiments = {
        "E1": "E1_gni_per_capita.csv",
        "E2": "E2_top15_spearman_hdi.csv",
        "E3": "E3_curated_6_themes.csv",
        "E4": "E4_all_passing_indicators.csv"
    }
    meta_cols = ["Country_Code", "Country_Name", "UNDP_HDI", "HDI_Category"]

    # =========================================================================
    # ROBUSTNESS TEST 1: 20 Different Random Seeds (K = 4)
    # =========================================================================
    print("=" * 78)
    print(" ROBUSTNESS TEST 1: K=4 CLUSTERING ACROSS 20 DIFFERENT RANDOM SEEDS")
    print("=" * 78)

    seed_summary = []
    seed_details = []

    for exp_name, filename in experiments.items():
        filepath = os.path.join(data_dir, filename)
        if not os.path.exists(filepath):
            continue

        df = pd.read_csv(filepath)
        df_valid = df[df["HDI_Category"].isin(HDI_TIER_ORDER)].copy()
        feature_cols = [c for c in df_valid.columns if c not in meta_cols]

        X = df_valid[feature_cols].to_numpy(dtype=float)
        y_true = df_valid["HDI_Category"].values

        purities = []
        for seed in range(20):
            # n_init=1 so each of the 20 random seeds represents a distinct random initialization
            km = LloydKMeans(n_clusters=4, max_iter=300, tol=1e-6, n_init=1, random_state=seed * 17 + 5)
            km.fit(X)
            pur, _, _ = compute_purity_nmi_ari(y_true, km.labels_)
            purities.append(pur)
            seed_details.append({"Experiment": exp_name, "Seed": seed, "Purity": round(pur, 4), "SSE": round(km.inertia_, 4)})

        mean_p = float(np.mean(purities))
        std_p = float(np.std(purities))
        min_p = float(np.min(purities))
        max_p = float(np.max(purities))
        range_p = max_p - min_p

        seed_summary.append({
            "Experiment": exp_name,
            "Features": len(feature_cols),
            "Seeds": 20,
            "Mean_Purity": round(mean_p, 4),
            "Std_Purity": round(std_p, 4),
            "Min_Purity": round(min_p, 4),
            "Max_Purity": round(max_p, 4),
            "Purity_Range": round(range_p, 4)
        })

    df_seed_summary = pd.DataFrame(seed_summary)
    print(df_seed_summary.to_string(index=False))
    df_seed_summary.to_csv(os.path.join(part_f_dir, "test1_20_seeds_purity_summary.csv"), index=False)
    pd.DataFrame(seed_details).to_csv(os.path.join(part_f_dir, "test1_20_seeds_all_runs.csv"), index=False)

    # =========================================================================
    # ROBUSTNESS TEST 2: Remove HDI Ingredients (Life Expectancy, Schooling & Income)
    # =========================================================================
    print("\n" + "=" * 78)
    print(" ROBUSTNESS TEST 2: REMOVE HDI INGREDIENTS & RECALCULATE PURITY (K = 4)")
    print("=" * 78)

    # All direct HDI ingredients and national income indicators
    hdi_ingredients = {
        "UNDP_Life_Expectancy",
        "UNDP_School_Life_Expectancy",
        "UNDP_Mean_Years_Schooling",
        "UNDP_GNI_Per_Capita",
        "NY.GDP.PCAP.CD",
        "NY.GDP.MKTP.CD",
        "NY.GDP.MKTP.KD",
        "NY.GNP.MKTP.CD",
        "NY.GNP.PCAP.CD"
    }

    no_hdi_summary = []

    for exp_name, filename in experiments.items():
        filepath = os.path.join(data_dir, filename)
        if not os.path.exists(filepath):
            continue

        df = pd.read_csv(filepath)
        df_valid = df[df["HDI_Category"].isin(HDI_TIER_ORDER)].copy()
        orig_features = [c for c in df_valid.columns if c not in meta_cols]
        y_true = df_valid["HDI_Category"].values

        # Original purity (10 random initializations, lowest SSE)
        km_orig = LloydKMeans(n_clusters=4, n_init=10, random_state=400)
        km_orig.fit(df_valid[orig_features].to_numpy(dtype=float))
        orig_purity, orig_nmi, orig_ari = compute_purity_nmi_ari(y_true, km_orig.labels_)

        # Filter out HDI ingredients
        filtered_features = [c for c in orig_features if c not in hdi_ingredients]
        removed_cols = [c for c in orig_features if c in hdi_ingredients]

        if len(filtered_features) == 0:
            # E1 consists solely of GNI per capita
            no_hdi_summary.append({
                "Experiment": exp_name,
                "Orig_Features": len(orig_features),
                "Remaining_Features": 0,
                "Removed_Indicators": ", ".join(removed_cols),
                "Orig_Purity": round(orig_purity, 4),
                "No_HDI_Purity": np.nan,
                "Purity_Change": np.nan
            })
            continue

        km_filtered = LloydKMeans(n_clusters=4, n_init=10, random_state=400)
        km_filtered.fit(df_valid[filtered_features].to_numpy(dtype=float))
        new_purity, new_nmi, new_ari = compute_purity_nmi_ari(y_true, km_filtered.labels_)
        no_hdi_summary.append({
            "Experiment": exp_name,
            "Orig_Features": len(orig_features),
            "Remaining_Features": len(filtered_features),
            "Removed_Indicators": ", ".join(removed_cols) if removed_cols else "None",
            "Orig_Purity": round(orig_purity, 4),
            "No_HDI_Purity": round(new_purity, 4),
            "Purity_Change": round(new_purity - orig_purity, 4)
        })

    df_no_hdi = pd.DataFrame(no_hdi_summary)
    print(df_no_hdi.to_string(index=False))
    df_no_hdi.to_csv(os.path.join(part_f_dir, "test2_remove_hdi_ingredients.csv"), index=False)

    # =========================================================================
    # ROBUSTNESS TEST 3: Repeat Analysis Separately for Each Year (2013–2017)
    # =========================================================================
    print("\n" + "=" * 78)
    print(" ROBUSTNESS TEST 3: YEAR-BY-YEAR ANALYSIS (2013, 2014, 2015, 2016, 2017)")
    print("=" * 78)

    wb_raw_path = find_raw_file("world_bank_65_indicators*.csv")
    undp_raw_path = find_raw_file("undp_hdi*.csv")

    if not wb_raw_path or not undp_raw_path:
        print("Warning: Raw panel CSVs not found for year-by-year test.")
    else:
        wb_panel = pd.read_csv(wb_raw_path)
        undp_panel = pd.read_csv(undp_raw_path)

        # Extract feature sets defined in E1..E4
        exp_feature_sets = {}
        for exp_name, filename in experiments.items():
            p = os.path.join(data_dir, filename)
            if os.path.exists(p):
                tmp_df = pd.read_csv(p)
                exp_feature_sets[exp_name] = [c for c in tmp_df.columns if c not in meta_cols]

        yearly_records = []
        years = [2013, 2014, 2015, 2016, 2017]

        for yr in years:
            wb_yr = wb_panel[wb_panel["Year"] == yr].drop(columns=["Year"])
            undp_yr = undp_panel[undp_panel["Year"] == yr].drop(columns=["Year"])
            merged_yr = pd.merge(undp_yr, wb_yr, on="Country_Code", how="inner")
            merged_yr["HDI_Category"] = merged_yr["UNDP_HDI"].apply(classify_hdi)
            merged_yr = merged_yr[merged_yr["HDI_Category"].isin(HDI_TIER_ORDER)].copy()

            for exp_name, target_cols in exp_feature_sets.items():
                avail_cols = [c for c in target_cols if c in merged_yr.columns]
                if not avail_cols:
                    continue

                # Apply the exact preprocessing rules for this year's slice
                valid_cols = [c for c in avail_cols if (merged_yr[c].isna().mean() * 100) <= 20]
                if not valid_cols:
                    continue

                sub_df = merged_yr[valid_cols].copy()
                sub_df = sub_df.fillna(sub_df.median())

                for col in valid_cols:
                    if abs(sub_df[col].skew()) > 1.0:
                        sub_df[col] = np.sign(sub_df[col]) * np.log1p(np.abs(sub_df[col]))

                stds = sub_df.std(ddof=0)
                non_const_cols = stds[stds > 0].index.tolist()
                if not non_const_cols:
                    continue

                sub_df = (sub_df[non_const_cols] - sub_df[non_const_cols].mean()) / stds[non_const_cols]
                X_yr = sub_df.to_numpy(dtype=float)
                y_yr = merged_yr.loc[sub_df.index, "HDI_Category"].values

                km_yr = LloydKMeans(n_clusters=4, n_init=10, random_state=400)
                km_yr.fit(X_yr)
                pur_yr, nmi_yr, ari_yr = compute_purity_nmi_ari(y_yr, km_yr.labels_)

                yearly_records.append({
                    "Experiment": exp_name,
                    "Year": yr,
                    "Countries": len(y_yr),
                    "Features_Used": len(non_const_cols),
                    "SSE": round(km_yr.inertia_, 4),
                    "Purity": round(pur_yr, 4),
                    "NMI": round(nmi_yr, 4),
                    "ARI": round(ari_yr, 4)
                })

        df_yearly = pd.DataFrame(yearly_records)

        if df_yearly.empty:
            print("Warning: No year-by-year records could be generated.")
        else:
            # Pivot view for quick comparison of Purity across 2013-2017
            pivot_purity = df_yearly.pivot(index="Experiment", columns="Year", values="Purity")
            pivot_purity = pivot_purity.reindex(columns=years)
            pivot_purity["5Yr_Mean_Purity"] = pivot_purity.mean(axis=1).round(4)
            pivot_purity["5Yr_Range"] = (
                pivot_purity[years].max(axis=1) - pivot_purity[years].min(axis=1)
            ).round(4)

            print("\nPurity Across Individual Years (2013–2017):")
            print(pivot_purity.to_string())
            df_yearly.to_csv(os.path.join(part_f_dir, "test3_yearly_2013_2017_metrics.csv"), index=False)
            pivot_purity.to_csv(os.path.join(part_f_dir, "test3_yearly_purity_pivot.csv"))

    print(f"\nAll Part F robustness tables saved inside:\n  {part_f_dir}")