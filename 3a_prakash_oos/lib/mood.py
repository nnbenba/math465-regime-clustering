import numpy as np

def mood_max(x):
    """Max standardized Mood statistic over split points; x has shape (..., t). Returns (max, argmax m)."""
    t = x.shape[-1]
    r = x.argsort(-1).argsort(-1) + 1.0                     # ranks 1..t (continuous data, no ties)
    cs = np.cumsum((r - (t + 1) / 2) ** 2, axis=-1)        # M'_m for m = 1..t
    m = np.arange(1, t + 1, dtype=float)
    n = t - m
    mu = m * (t**2 - 1) / 12
    sd = np.sqrt(np.maximum(m * n * (t + 1) * (t**2 - 4) / 180, 1e-300))
    z = np.abs(cs - mu) / sd
    z[..., :1] = 0; z[..., t - 2:] = 0                     # splits m = 2..t-2 only
    return z.max(-1), z.argmax(-1) + 1                     # m = size of first segment
