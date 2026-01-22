import numpy as np
from numba import jit

# ----------------- THE "HEAVY" OPTIMIZATION -----------------
# @jit(nopython=True) compiles this to Machine Code for C++ speed.
@jit(nopython=True)
def compute_distances_optimized(X, centroids):
    """
    Computes Euclidean distance between every pixel and every centroid.
    Hand-written to be Numba-compatible (avoiding complex NumPy broadcasting for raw speed).
    """
    n_samples = X.shape[0]
    n_clusters = centroids.shape[0]
    distances = np.zeros((n_samples, n_clusters))

    for i in range(n_samples):
        for j in range(n_clusters):
            dist = 0.0
            for k in range(3): # R, G, B
                diff = X[i, k] - centroids[j, k]
                dist += diff * diff
            distances[i, j] = np.sqrt(dist)
            
    return distances

class KMeansEngine:
    def __init__(self, k=3, max_iters=50, tol=1e-4):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.centroids = None
        self.labels = None

    def predict(self, X):
        """
        Assigns new pixels to the nearest centroids found during fit.
        """
        X = X.astype(np.float32)
        # We run the distance calculation just ONCE, not 50 times
        distances = compute_distances_optimized(X, self.centroids)
        return np.argmin(distances, axis=1)

    def fit(self, X):
        # Convert to float32 for faster processing
        X = X.astype(np.float32)
        
        # Random Initialization
        np.random.seed(42)
        indices = np.random.choice(X.shape[0], self.k, replace=False)
        self.centroids = X[indices]

        for i in range(self.max_iters):
            # Numba Optimized Distance Calculation
            distances = compute_distances_optimized(X, self.centroids)
            
            # Assignment
            self.labels = np.argmin(distances, axis=1)

            # Update Centroids
            new_centroids = np.zeros_like(self.centroids)
            for j in range(self.k):
                # Boolean indexing is fast in NumPy
                points = X[self.labels == j]
                if len(points) > 0:
                    new_centroids[j] = points.mean(axis=0)
                else:
                    # Handle empty cluster (re-initialize randomly)
                    new_centroids[j] = X[np.random.choice(len(X))]

            # Convergence Check
            if np.all(np.abs(new_centroids - self.centroids) < self.tol):
                break
            
            self.centroids = new_centroids
            
        return self.centroids, self.labels