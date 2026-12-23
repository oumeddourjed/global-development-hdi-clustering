import os
import numpy as np
import pandas as pd


class LloydKMeans:
    """
    From-scratch implementation of Lloyd's K-Means clustering algorithm
    using Euclidean distance and the Squared-Error (WCSS) criterion.
    """

    def __init__(self, n_clusters=4, max_iter=300, tol=1e-6, n_init=10, init="kmeans++", random_state=42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.init = init
        self.random_state = random_state

        self.centroids_ = None
        self.labels_ = None
        self.inertia_ = np.inf  # Squared-error criterion (WCSS)
        self.n_iter_ = 0

    @staticmethod
    def _euclidean_distance_matrix(X, centroids):
        """
        Computes the exact pairwise Euclidean distance matrix of shape (n_samples, n_clusters):
        d(x_i, mu_j) = sqrt(sum_m (x_im - mu_jm)^2)
        """
        # diff shape: (n_samples, n_clusters, n_features)
        diff = X[:, np.newaxis, :] - centroids[np.newaxis, :, :]
        return np.sqrt(np.sum(diff ** 2, axis=2))

    def _initialize_centroids(self, X, rng):
        n_samples, _ = X.shape
        if self.init == "random":
            indices = rng.choice(n_samples, size=self.n_clusters, replace=False)
            return X[indices].copy()

        # K-Means++ initialization (probabilistic seeding proportional to squared Euclidean distance)
        centroids = np.empty((self.n_clusters, X.shape[1]), dtype=float)
        first_idx = rng.integers(0, n_samples)
        centroids[0] = X[first_idx]

        for c in range(1, self.n_clusters):
            dist_matrix = self._euclidean_distance_matrix(X, centroids[:c])
            min_sq_dist = np.min(dist_matrix ** 2, axis=1)
            probs = min_sq_dist / np.sum(min_sq_dist)
            next_idx = rng.choice(n_samples, p=probs)
            centroids[c] = X[next_idx]

        return centroids

    def _compute_squared_error(self, X, labels, centroids):
        """
        Computes the Squared-Error Criterion (Within-Cluster Sum of Squares / Inertia):
        J = sum_{j=1}^k sum_{x_i in C_j} ||x_i - mu_j||_2^2
        """
        total_sq_error = 0.0
        for j in range(self.n_clusters):
            cluster_points = X[labels == j]
            if len(cluster_points) > 0:
                sq_dists = np.sum((cluster_points - centroids[j]) ** 2)
                total_sq_error += sq_dists
        return float(total_sq_error)

    def _run_single_lloyd(self, X, rng):
        centroids = self._initialize_centroids(X, rng)
        prev_sse = np.inf

        for iteration in range(1, self.max_iter + 1):
            # Step 1 (Assignment): Assign each sample to the closest centroid via Euclidean distance
            distances = self._euclidean_distance_matrix(X, centroids)
            labels = np.argmin(distances, axis=1)

            # Compute current Squared-Error Criterion
            sse = self._compute_squared_error(X, labels, centroids)

            # Step 2 (Update): Recompute centroids as the mean of assigned points
            new_centroids = np.zeros_like(centroids)
            for j in range(self.n_clusters):
                cluster_points = X[labels == j]
                if len(cluster_points) > 0:
                    new_centroids[j] = np.mean(cluster_points, axis=0)
                else:
                    # Re-seed an empty cluster to a random data point
                    new_centroids[j] = X[rng.integers(0, X.shape[0])]

            # Check convergence on centroid shift and squared-error change
            centroid_shift = np.sqrt(np.sum((new_centroids - centroids) ** 2))
            centroids = new_centroids

            if abs(prev_sse - sse) <= self.tol and centroid_shift <= self.tol:
                final_distances = self._euclidean_distance_matrix(X, centroids)
                labels = np.argmin(final_distances, axis=1)
                sse = self._compute_squared_error(X, labels, centroids)
                return centroids, labels, sse, iteration

            prev_sse = sse

        final_distances = self._euclidean_distance_matrix(X, centroids)
        labels = np.argmin(final_distances, axis=1)
        sse = self._compute_squared_error(X, labels, centroids)
        return centroids, labels, sse, self.max_iter

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)

        best_sse = np.inf
        for _ in range(self.n_init):
            centroids, labels, sse, n_iter = self._run_single_lloyd(X, rng)
            if sse < best_sse:
                best_sse = sse
                self.centroids_ = centroids
                self.labels_ = labels
                self.inertia_ = sse
                self.n_iter_ = n_iter

        return self


# =========================================================
# Run LloydKMeans across E1, E2, E3, and E4 + Verify
# =========================================================
if __name__ == "__main__":
    data_dir = r"C:\Users\oumed\Downloads\project da"
    datasets = {
        "E1": "E1_gni_per_capita.csv",
        "E2": "E2_top15_spearman_hdi.csv",
        "E3": "E3_curated_6_themes.csv",
        "E4": "E4_all_passing_indicators.csv"
    }

    meta_cols = ["Country_Code", "Country_Name", "UNDP_HDI", "HDI_Category"]

    # Optional verification against scikit-learn (if installed)
    try:
        from sklearn.cluster import KMeans as SklearnKMeans
        has_sklearn = True
    except ImportError:
        has_sklearn = False

    print("=== Lloyd's Algorithm Results (k=4, Euclidean Distance, Squared-Error Criterion) ===\n")

    for name, filename in datasets.items():
        filepath = os.path.join(data_dir, filename)
        if not os.path.exists(filepath):
            print(f"[{name}] File not found: {filepath} (skipping)")
            continue

        df = pd.read_csv(filepath)
        feature_cols = [c for c in df.columns if c not in meta_cols]
        X = df[feature_cols].to_numpy(dtype=float)

        # 1. Fit our from-scratch Lloyd's K-Means
        model = LloydKMeans(n_clusters=4, max_iter=300, tol=1e-6, n_init=20, random_state=42)
        model.fit(X)

        # Save cluster assignments to a new CSV
        df_out = df[meta_cols].copy()
        df_out["Cluster_ID"] = model.labels_
        out_path = os.path.join(data_dir, f"{name}_lloyd_clusters.csv")
        df_out.to_csv(out_path, index=False)

        # 2. Verify against scikit-learn's KMeans (which also uses Lloyd's algorithm)
        verify_msg = ""
        if has_sklearn:
            sk_model = SklearnKMeans(n_clusters=4, algorithm="lloyd", n_init=20, tol=1e-6, random_state=42)
            sk_model.fit(X)
            diff_pct = abs(model.inertia_ - sk_model.inertia_) / sk_model.inertia_ * 100
            verify_msg = f" | sklearn SSE: {sk_model.inertia_:8.2f} (diff: {diff_pct:.4f}%)"

        print(
            f"[{name}] Features: {len(feature_cols):2d} | "
            f"Converged in {model.n_iter_:2d} iters | "
            f"Squared-Error (WCSS): {model.inertia_:8.2f}{verify_msg}"
        )
