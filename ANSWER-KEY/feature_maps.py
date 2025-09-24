"""
_feature_maps.py — this file creates extra "features" (extra columns).

Why do we add features?
- Our simple model (logistic regression) makes straight cuts.
- The moons are curved. Straight cuts are not good enough.
- If we build new columns like sin(x1) and cos(x2), the model can use them.
- In the bigger space (x1, x2, sin(x1), cos(x2), ...), a straight cut becomes a curved cut when we look back at x1 vs x2.

We provide three functions:
1) identity_feature_map: no extras (just x1 and x2) — the baseline.
2) quantum_inspired_feature_map: adds sine, cosine, squares, and a product.
3) my_feature_map: a tiny spot where you can try your own idea.
"""

# NumPy gives us math functions like sin and cos and also helps stack columns.
import numpy as np


def identity_feature_map(X):
    """
    Baseline: return only the original two columns.
    This lets us see how the plain model behaves with no help.
    """
    # Take x1 and x2 out of X (X has 2 columns).
    x1, x2 = X[:, 0], X[:, 1]

    # np.c_[x1, x2] means "put x1 and x2 side by side as two columns".
    return np.c_[x1, x2]


def quantum_inspired_feature_map(X):
    """
    Add curved features that help the model bend around the moons.

    We will return these columns:
      x1, x2, sin(x1), cos(x2), x1*x2, x1**2, x2**2
    """
    # Get the original x1 and x2.
    x1, x2 = X[:, 0], X[:, 1]

    # Always keep the originals so the model still knows where points are.
    cols = [x1, x2]

    # Now add the helpful curved columns.
    cols += [
        np.sin(x1),   # a wavy version of x1 (left-right wiggles)
        np.cos(x2),   # a wavy version of x2 (up-down wiggles)
        x1 * x2,      # mixes x1 and x2 together; useful for "slanted" curves
        x1**2,        # a simple curve (parabola) in the x1 direction
        x2**2,        # a simple curve (parabola) in the x2 direction
    ]

    # Stack all columns into one table and return it.
    return np.c_[*cols]


def my_feature_map(X):
    """
    A very small custom map. This is where students can try their own idea.

    We keep x1, x2 and add one extra column that mixes sin and cos gently.
    """
    x1, x2 = X[:, 0], X[:, 1]
    cols = [x1, x2]

    # This single extra column makes a soft, curvy pattern.
    cols += [np.sin(1.5 * x1) + np.cos(0.5 * x2)]

    return np.c_[*cols]
