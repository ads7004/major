import numpy as np

def load_lidar_cloud(npoints=1024):

    # Load YOUR LiDAR cloud
    points = np.load("lidar_cloud.npy")

    # Normalize (CRITICAL)
    centroid = np.mean(points, axis=0)
    points = points - centroid

    scale = np.max(np.linalg.norm(points, axis=1))
    points = points / scale

    # Sample fixed number of points
    idx = np.random.choice(len(points), npoints, replace=True)
    points = points[idx]

    return points