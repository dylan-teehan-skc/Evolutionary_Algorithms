"""Small numeric helpers shared across packages."""


def clamp(value, low, high):
    return max(low, min(high, value))
