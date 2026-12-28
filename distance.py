import numpy as np


# How far ahead the closest edge of a labelled car is.
# Lidar only sees the side facing us, so comparing with the box centre
# would add up to half a car length of error that isn't real.
def nearest_edge_distance(dimensions, location, rotation_y):
    _, width, length = dimensions
    reach = (abs(length / 2 * np.sin(rotation_y))
             + abs(width / 2 * np.cos(rotation_y)))
    return location[2] - reach


# 5th percentile instead of the minimum, so one stray point can't decide the distance
def measured_distance(points):
    return np.percentile(points[:, 2], 5)
