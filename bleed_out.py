import numpy as np


# same limits as in step 4: half a car's width, height and length around the median
def remove_bleed_out(points):
    distance = np.abs(points - np.median(points, axis=0))
    return (distance < [1.5, 1.0, 3.0]).all(axis=1)
