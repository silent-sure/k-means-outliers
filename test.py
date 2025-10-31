import k_means_outliers

import numpy as np
from csv import DictReader

def normalize(arr):
	mean, std = np.mean(arr, axis= 0), np.std(arr, axis= 0)
	for x in arr:
		x -= mean
		x /= std

with open('data.csv', newline= '') as data:
	reader = DictReader(data, fieldnames= [None] + list(range(13)))
	points = []
	for row in reader:
		points.append(np.array(list(np.float64(row[i]) for i in range(13))))
normalize(points)
cluster, detected_outliers = k_means_outliers.k_means_mm(points, 2)
print(len(detected_outliers), 'outliers detected:')
print(detected_outliers)
