"""Small numeric helpers shared across packages."""


def limit_to_range(value, low, high):
    """`value` limited to the range [low, high]."""
    return max(low, min(high, value))
