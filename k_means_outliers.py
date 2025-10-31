import numpy as np
from copy import deepcopy
from random import sample

def k_means_mm(points, n_clusters, outliers_proportion = .1, max_iters = 1000, tol = 1e-5):
	n_points = len(points)
	n_outliers = int(n_points * outliers_proportion)
	center = sample(points, n_clusters)
	iters = 0
	while True:
		iters += 1
		dist = [float('inf') for _ in range(n_points)]
		belong = [None for _ in range(n_points)]
		for i in range(n_points):
			x = points[i]
			for j in range(n_clusters):
				cur_dist = ((center[j] - x) ** 2).sum()
				if cur_dist < dist[i]:
					dist[i], belong[i] = cur_dist, j
		partitioned_indices = np.argpartition(dist, -n_outliers)
		new_center = [np.zeros(points[0].size) for _ in range(n_clusters)]
		cluster_size = [0 for _ in range(n_clusters)]
		for i in partitioned_indices[:-n_outliers]:
			new_center[belong[i]] += points[i]
			cluster_size[belong[i]] += 1
		centers_shift = 0.
		for i in range(n_clusters):
			new_center[i] /= cluster_size[i]
			centers_shift += ((new_center[i] - center[i]) ** 2).sum()
		if iters >= max_iters or centers_shift < tol * tol:
			ret = partitioned_indices[-n_outliers:]
			ret.sort()
			return new_center, ret
		center = deepcopy(new_center)
