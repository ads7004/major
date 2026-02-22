import numpy as np

def fake_scan(num_points=2000):

    angles = np.linspace(0, 2*np.pi, num_points)
    distances = 2.5 + np.random.normal(0, 0.05, num_points)

    points = []

    for r, theta in zip(distances, angles):
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        z = 0

        points.append([x, y, z])

    return np.array(points)

cloud = fake_scan()

np.save("lidar_cloud.npy", cloud)

print("Fake cloud saved:", cloud.shape)