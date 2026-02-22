import numpy as np
import matplotlib.pyplot as plt
import time

plt.figure()

while True:

    pts = np.load("lidar_cloud.npy")   # Reload cloud each frame

    x = pts[:, 0]
    y = pts[:, 1]

    plt.cla()   # Clear previous frame ⭐

    plt.scatter(x, y, s=2)

    plt.title("Live LiDAR View")
    plt.xlabel("X")
    plt.ylabel("Y")

    plt.axis('equal')   # CRITICAL

    plt.pause(0.01)     # Small refresh delay ⭐