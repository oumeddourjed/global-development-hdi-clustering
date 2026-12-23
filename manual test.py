import numpy as np


class LloydKMeans:
    """
    From-scratch implementation of Lloyd's K-Means clustering algorithm
    using Euclidean distance and the Squared-Error (WCSS) criterion.
    """

    def __init__(self, n_clusters=2, max_iter=300, tol=1e-6, n_init=1, init="kmeans++", random_state=42, verbose=False):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.init = init
        self.random_state = random_state
        self.verbose = verbose

        self.centroids_ = None
        self.labels_ = None
        self.inertia_ = np.inf
        self.n_iter_ = 0

    @staticmethod
    def _euclidean_distance_matrix(X, centroids):
        diff = X[:, np.newaxis, :] - centroids[np.newaxis, :, :]
        return np.sqrt(np.sum(diff ** 2, axis=2))

    def _initialize_centroids(self, X, rng):
        if isinstance(self.init, np.ndarray):
            return self.init.copy()

        n_samples, _ = X.shape
        if self.init == "random":
            indices = rng.choice(n_samples, size=self.n_clusters, replace=False)
            return X[indices].copy()

        centroids = np.empty((self.n_clusters, X.shape[1]), dtype=float)
        centroids[0] = X[rng.integers(0, n_samples)]
        for c in range(1, self.n_clusters):
            dist_matrix = self._euclidean_distance_matrix(X, centroids[:c])
            min_sq_dist = np.min(dist_matrix ** 2, axis=1)
            probs = min_sq_dist / np.sum(min_sq_dist)
            centroids[c] = X[rng.choice(n_samples, p=probs)]
        return centroids

    def _compute_squared_error(self, X, labels, centroids):
        total_sq_error = 0.0
        for j in range(self.n_clusters):
            cluster_points = X[labels == j]
            if len(cluster_points) > 0:
                total_sq_error += np.sum((cluster_points - centroids[j]) ** 2)
        return float(total_sq_error)

    def _run_single_lloyd(self, X, rng, point_names=None):
        centroids = self._initialize_centroids(X, rng)
        if point_names is None:
            point_names = [f"P{i+1}" for i in range(len(X))]

        if self.verbose:
            print("=== INITIALIZATION ===")
            for j in range(self.n_clusters):
                print(f"  Initial Centroid C{j+1}: ({centroids[j, 0]:.4f}, {centroids[j, 1]:.4f})")
            print()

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
                    new_centroids[j] = X[rng.integers(0, X.shape[0])]

            # Compute Squared-Error Criterion with updated centroids
            sse = self._compute_squared_error(X, labels, new_centroids)
            centroid_shift = np.sqrt(np.sum((new_centroids - centroids) ** 2))

            if self.verbose:
                print(f"--- Iteration {iteration} ---")
                print("  Euclidean Distances & Assignments:")
                for idx, name in enumerate(point_names):
                    d_str = " | ".join([f"d(C{j+1})={distances[idx, j]:.4f}" for j in range(self.n_clusters)])
                    print(f"    {name} ({X[idx, 0]:.1f}, {X[idx, 1]:.1f}): {d_str} -> Cluster C{labels[idx] + 1}")

                print("  Cluster Memberships:")
                for j in range(self.n_clusters):
                    members = [point_names[i] for i in range(len(X)) if labels[i] == j]
                    print(f"    Cluster C{j+1}: {{{', '.join(members)}}}")

                print("  New Centroid Coordinates:")
                for j in range(self.n_clusters):
                    print(f"    Centroid C{j+1}: ({new_centroids[j, 0]:.4f}, {new_centroids[j, 1]:.4f})")

                print(f"  Squared-Error (WCSS): {sse:.4f}\n")

            centroids = new_centroids

            if abs(prev_sse - sse) <= self.tol and centroid_shift <= self.tol:
                if self.verbose:
                    print(f"*** CONVERGED AT ITERATION {iteration} (No change in centroids or assignments) ***\n")
                return centroids, labels, sse, iteration

            prev_sse = sse

        return centroids, labels, prev_sse, self.max_iter

    def fit(self, X, point_names=None):
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(self.random_state)

        best_sse = np.inf
        for _ in range(self.n_init):
            centroids, labels, sse, n_iter = self._run_single_lloyd(X, rng, point_names=point_names)
            if sse < best_sse:
                best_sse = sse
                self.centroids_ = centroids
                self.labels_ = labels
                self.inertia_ = sse
                self.n_iter_ = n_iter
        return self


if __name__ == "__main__":
    points = np.array([
        [2.0, 5.0],   # P1
        [3.0, 10.0],  # P2
        [8.0, 12.0],  # P3
        [3.0, 6.0],   # P4
        [1.0, 4.0]    # P5
    ])
    point_names = ["P1", "P2", "P3", "P4", "P5"]

    # Initial centroids: P1 (2, 5) and P5 (1, 4)
    init_centroids = np.array([
        [2.0, 5.0],
        [1.0, 4.0]
    ])

    model = LloydKMeans(n_clusters=2, init=init_centroids, n_init=1, verbose=True)
    model.fit(points, point_names=point_names)

    print("========================================")
    print("             FINAL CLUSTERS             ")
    print("========================================")
    for j in range(model.n_clusters):
        members = [f"{point_names[i]}({points[i,0]:.0f},{points[i,1]:.0f})" for i in range(len(points)) if model.labels_[i] == j]
        print(f"Cluster C{j+1} [Final Centroid = ({model.centroids_[j, 0]:.4f}, {model.centroids_[j, 1]:.4f})]:")
        print(f"  Members: {{{', '.join(members)}}}")
    print(f"\nTotal Iterations       : {model.n_iter_}")
    print(f"Final Squared-Error    : {model.inertia_:.4f}")
