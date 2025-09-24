"""
feature_maps.py — your job is to add extra features.

We will make 3 functions:
1. identity_feature_map: returns just x1 and x2.
2. quantum_inspired_feature_map: returns x1, x2 plus sin, cos, squares, etc.
3. my_feature_map: your chance to try your own feature!
"""

# TODO: import numpy as np

def identity_feature_map(X):
    """Return only x1 and x2 (baseline)."""
    # TODO: extract x1 and x2 from X
    # TODO: return np.c_[x1, x2]
    pass

def quantum_inspired_feature_map(X):
    """Return x1, x2, plus sine, cosine, and polynomial features."""
    # TODO: extract x1 and x2
    # TODO: make new columns: np.sin(x1), np.cos(x2), x1*x2, x1**2, x2**2
    # TODO: return np.c_[all columns]
    pass

def my_feature_map(X):
    """Make your own small extra feature."""
    # TODO: extract x1 and x2
    # TODO: keep x1, x2, then add one extra column of your choice
    pass
