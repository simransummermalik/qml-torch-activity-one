"""
plotting.py — your job is to make plots.

We need:
1. plot_dataset — scatter plot of the moons.
2. plot_decision_boundary — colored background showing model predictions.
"""

# TODO: import numpy as np
# TODO: import matplotlib.pyplot as plt

def plot_dataset(X, y, title: str = "Moons Dataset"):
    """Show the raw moons dataset."""
    # TODO: make a scatter plot of X[:,0] vs X[:,1], colored by y
    # TODO: add title and axis labels
    # TODO: show the plot
    pass

def plot_decision_boundary(clf, X, y, title: str = "Decision Boundary"):
    """
    Show how the model separates the moons.
    """
    # TODO: create a grid of points using np.meshgrid
    # TODO: predict the class for each grid point with clf.predict
    # TODO: reshape results back into a grid
    # TODO: draw a contour plot of predictions
    # TODO: scatter plot the real data points
    # TODO: add title and labels
    # TODO: show the plot
    pass
