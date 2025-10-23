"""
_util.py — your job is to create the moons dataset.

Steps:
1. Import the dataset function.
2. Import the split function.
3. Define load_moons to generate and split the dataset.
"""

# TODO: import make_moons from sklearn.datasets
from sklearn.datasets import make_moons
# TODO: import train_test_split from sklearn.model_selection
from sklearn.model_selection import train_test_split
def load_moons(test_size: float = 0.30, noise: float = 0.20, random_state: int = 42):
    """
    Make the moons dataset and split it into training and testing.

    test_size: how much data to keep for testing (30% by default)
    noise: how messy the moons are (bigger = harder)
    random_state: keep results the same every time
    """
    # TODO: call make_moons with 300 samples and the given noise
    x,y=make_moons (n_samples=300, noise=noise, random_state=0)
    # TODO: split into train and test with train_test_split
    # TODO: return X_train, X_test, y_train, y_test
    return train_test_split(x,y, test_size=test_size, random_state= random_state)
