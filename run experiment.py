import os
import numpy as np
import pandas as pd


class LloydKMeans:
    """
    From-scratch implementation of Lloyd's K-Means clustering algorithm
    using Euclidean distance and the Squared-Error (SSE / WCSS) criterion.
    """

    def __init__(self, n_clusters=4, max_iter=300, tol=1e-6, n_init=10, init="random", random_state=42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.init = init
        self.random_state = random_state

        self.centroids_ = None
        self.labels_ = None
        self.inertia_ = np.inf   # Best (lowest) SSE across all initializations
        self.all_sses_ = []      # SSE recorded for each of the n_init runs
        self.n_iter_ = 0

    @staticmethod
    def _euclidean_distance_matrix(X, centroids):
        diff = X[:, np.newaxis, :] - centroids[np.newaxis, :, :]
        return np.sqrt(np.sum(diff ** 2, axis=2))

    def _initialize_centroids(self, X, rng):
        n_samples, _ = X.shape
        if self.init == "random":
            # Randomly pick K distinct data points as initial centroids
            indices = rng.choice(n_samples, size=self.n_clusters, replace=False)
            return X[indices].copy()

        # Optional K-Means++ initialization
        centroids = np.empty((self.n_clusters, X.shape[1]), dtype=float)
        centroids[0] = X[rng.integers(0, n_samples)]
        for c in range(1, self.n_clusters):
            dist_matrix = self._euclidean_distance_matrix(X, centroids[:c])
            min_sq_dist = np.min(dist_matrix ** 2, axis=1)
            probs = min_sq_dist / np.sum(min_sq_dist)
            centroids[c] = X[rng.choice(n_samples, p=probs)]
        return centroids

    def _compute_sse(self, X, labels, centroids):
        """Computes Sum of Squared Errors (SSE): sum_{j=1}^K sum_{x in C_j} ||x - mu_j||_2^2"""
        total_sse = 0.0
        for j in range(self.n_clusters):
            cluster_points = X[labels == j]
            if len(cluster_points) > 0:
                total_sse += np.sum((cluster_points - centroids[j]) ** 2)
        return float(total_sse)

    def _run_single_lloyd(self, X, rng):
        centroids = self._initialize_centroids(X, rng)
        prev_sse = np.inf

        for iteration in range(1, self.max_iter + 1):
            # Step 1: Assignment via Euclidean distance
            distances = self._euclidean_distance_matrix(X, centroids)
            labels = np.argmin(distances, axis=1)

            # Step 2: Update centroids
            new_centroids = np.zeros_like(centroids)
            for j in range(self.n_clusters):
                cluster_points = X[labels == j]
                if len(cluster_points) > 0:
                    new_centroids[j] = np.mean(cluster_points, axis=0)
                else:
                    # Handle empty cluster by re-sampling a random data point
                    new_centroids[j] = X[rng.integers(0, X.shape[0])]

            sse = self._compute_sse(X, labels, new_centroids)
            centroid_shift = np.sqrt(np.sum((new_centroids - centroids) ** 2))
            centroids = new_centroids

            if abs(prev_sse - sse) <= self.tol and centroid_shift <= self.tol:
                return centroids, labels, sse, iteration

            prev_sse = sse

        return centroids, labels, prev_sse, self.max_iter

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.all_sses_ = []
        best_sse = np.inf

        # Run n_init times with different random initializations and keep the lowest SSE
        for run_idx in range(self.n_init):
            run_rng = np.random.default_rng(self.random_state + run_idx)
            centroids, labels, sse, n_iter = self._run_single_lloyd(X, run_rng)
            self.all_sses_.append(sse)

            if sse < best_sse:
                best_sse = sse
                self.centroids_ = centroids
                self.labels_ = labels
                self.inertia_ = sse
                self.n_iter_ = n_iter

        return self


# =========================================================
# Run Experiments E1, E2, E3, E4 for K = 2..10 (10 runs each)
# =========================================================
if __name__ == "__main__":
    data_dir = r"C:\Users\oumed\Downloads\project da"
    results_dir = os.path.join(data_dir, "experiment_results")
    os.makedirs(results_dir, exist_ok=True)

    experiments = {
        "E1": "E1_gni_per_capita.csv",
        "E2": "E2_top15_spearman_hdi.csv",
        "E3": "E3_curated_6_themes.csv",
        "E4": "E4_all_passing_indicators.csv"
    }

    meta_cols = ["Country_Code", "Country_Name", "UNDP_HDI", "HDI_Category"]
    k_values = range(2, 11)   # K = 2 through K = 10
    n_runs = 10               # 10 random initializations per K

    summary_records = []

    for exp_name, filename in experiments.items():
        filepath = os.path.join(data_dir, filename)
        if not os.path.exists(filepath):
            print(f"[{exp_name}] File not found: {filepath} (skipping)")
            continue

        df = pd.read_csv(filepath)
        feature_cols = [c for c in df.columns if c not in meta_cols]
        X = df[feature_cols].to_numpy(dtype=float)

        print(f"\n=======================================================")
        print(f" Experiment {exp_name}: {filename} ({X.shape[0]} countries, {X.shape[1]} features)")
        print(f"=======================================================")
        print(f"{'K':>3} | {'Lowest SSE':>12} | {'Mean SSE (10 runs)':>18} | {'Worst SSE':>12} | {'Iters':>5}")
        print("-" * 62)

        # Store all cluster assignments for K=2..10 in one table per experiment
        assignments_df = df[meta_cols].copy()

        for k in k_values:
            model = LloydKMeans(
                n_clusters=k,
                max_iter=300,
                tol=1e-6,
                n_init=n_runs,
                init="random",
                random_state=100 * k
            )
            model.fit(X)

            lowest_sse = model.inertia_
            mean_sse = float(np.mean(model.all_sses_))
            worst_sse = float(np.max(model.all_sses_))

            print(f"{k:>3} | {lowest_sse:>12.4f} | {mean_sse:>18.4f} | {worst_sse:>12.4f} | {model.n_iter_:>5}")

            # Save best cluster labels for this K
            assignments_df[f"Cluster_K{k}"] = model.labels_

            summary_records.append({
                "Experiment": exp_name,
                "Num_Features": X.shape[1],
                "K": k,
                "Runs": n_runs,
                "Lowest_SSE": round(lowest_sse, 4),
                "Mean_SSE": round(mean_sse, 4),
                "Worst_SSE": round(worst_sse, 4),
                "Std_SSE": round(float(np.std(model.all_sses_)), 4),
                "Best_Run_Iterations": model.n_iter_
            })

        # Save all K=2..10 cluster assignments for this experiment
        assign_out = os.path.join(results_dir, f"{exp_name}_clusters_K2_to_K10.csv")
        assignments_df.to_csv(assign_out, index=False)

    # Save master SSE summary table across all experiments and K values
    summary_df = pd.DataFrame(summary_records)
    summary_out = os.path.join(results_dir, "all_experiments_SSE_summary.csv")
    summary_df.to_csv(summary_out, index=False)

    print(f"\nDone! Saved master SSE summary to:\n  {summary_out}")
    print(f"Saved country cluster assignments (K=2..10) for each experiment inside:\n  {results_dir}")
