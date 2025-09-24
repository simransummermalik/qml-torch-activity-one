"""
_util.py — this file only makes the dataset we will use.

Think of it like a kitchen helper that prepares ingredients.
It gives us X (the positions of points) and y (which moon each point belongs to).
"""

# We import a ready-made toy dataset shaped like two moons.
from sklearn.datasets import make_moons

# We import a helper to split data into "training" and "testing" parts.
# Training is what the model learns from. Testing is what we use to check it.
from sklearn.model_selection import train_test_split


def load_moons(test_size: float = 0.30, noise: float = 0.20, random_state: int = 42):
    """
    This function creates the moons dataset and splits it for us.

    test_size:   how much data to save for testing (0.30 means 30% of the points)
    noise:       how messy the moons are (bigger number = harder problem)
    random_state:keeps the split the same every time so results repeat
    """
    # make_moons builds 300 points shaped like two moons.
    # X holds the coordinates (x1, x2). y holds the labels (0 or 1).
    X, y = make_moons(n_samples=300, noise=noise, random_state=0)

    # train_test_split breaks the data into two parts: training and testing.
    # We return all four pieces so the caller can use them.
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
