import numpy as np


def euclidian_dist(x, y):
    a = x-y
    return np.linalg.norm(a)



def k_means_clustering(points: list[tuple[float, ...]], k: int, initial_centroids: list[tuple[float, ...]], max_iterations: int) -> list[tuple[float, ...]]:

    points = np.array(points)
    centroids = np.array(initial_centroids)
    prev = centroids
    
    for i in range(max_iterations):
        D = np.linalg.norm(points[:, np.newaxis, :] - centroids, axis=2)
        close_points = np.argmin(D, axis=1)
        new_centroids = np.zeros_like(centroids, dtype=np.float32)
        for i in range(k):
            if len(points[close_points == i]) == 0:
                new_centroids[i] = prev[i]
            else:
                new_centroids[i] = np.mean(points[close_points == i], axis=0)

        prev = new_centroids

    return [tuple(c) for c in new_centroids]