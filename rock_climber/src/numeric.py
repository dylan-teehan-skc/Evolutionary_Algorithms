"""Small numeric helpers shared across packages."""


def clamp(value, low, high):
    """`value` limited to the range [low, high]."""
    return max(low, min(high, value))
