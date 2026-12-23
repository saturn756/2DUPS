"""Shared tone curve for near-white highlights and signal core thresholds."""
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=8, typed=True)
def white_reduction(strength: int) -> np.ndarray:
    """Subtract this much from all channels, indexed by their common minimum."""
    if type(strength) is not int or not 0 <= strength <= 50:
        raise ValueError("glare_strength must be an integer in [0, 50]")
    # Cap the slope below one to preserve ordering along the neutral axis.
    white = np.maximum(np.arange(256) - 150, 0) / 105.0
    lut = np.rint(strength * white**2).astype(np.uint8)
    lut.setflags(write=False)
    return lut
