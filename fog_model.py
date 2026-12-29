import numpy as np

# Meteorologists call it "visibility" when 5% of the light is left: ln(1 / 0.05)
LN20 = np.log(20)


def visibility(attenuation):
    return LN20 / attenuation


def attenuation(visibility_m):
    return LN20 / visibility_m


# Share of the light that survives. Times 2 because it has to come back too.
def light_left(distance, alpha):
    return np.exp(-2 * alpha * distance)


# The Velodyne reports how reflective a surface is, already corrected for distance.
# Dividing by distance squared brings back how much light really arrived.
def received_light(distance, strength, alpha):
    # 0 means "very dark", not "no echo", otherwise the point would not be in the file
    strength = np.maximum(strength, 0.5)
    return strength / distance**2 * light_left(distance, alpha)


def survives_fog(distance, strength, alpha, threshold):
    return received_light(distance, strength, alpha) > threshold


# Straight line through log(fog / clear), its slope is -2 * attenuation.
# The offset takes up everything that does not depend on distance.
def fit_attenuation(distance, clear, fog, weights):
    (slope, _), covariance = np.polyfit(distance, np.log(fog / clear), 1, w=weights, cov=True)
    return -slope / 2, np.sqrt(covariance[0, 0]) / 2
