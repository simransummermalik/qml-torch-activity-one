"""
_plotting.py — this file draws pictures.

We have two jobs:
1) plot_dataset: show the raw points so we can see the two moons.
2) plot_decision_boundary: color the plane by the model's predictions so we see the "cut line".
"""

# NumPy helps us make number grids for drawing the colored background.
import numpy as np

# Matplotlib is the common Python plotting library.
import matplotlib.pyplot as plt


def plot_dataset(X, y, title: str = "Moons Dataset"):
    """
    Draw the raw points.
    X: a table with two columns (x1 and x2)
    y: a list of 0s and 1s telling which moon each point belongs to
    """
    # Make a new picture that is 6 inches by 5 inches.
    plt.figure(figsize=(6, 5))

    # Draw each point as a dot.
    # x-values are in X[:, 0]; y-values are in X[:, 1].
    # We color the dots by their label y so the two moons show up.
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors="k", cmap="coolwarm")

    # Add a title and names for the x and y axes so people know what they see.
    plt.title(title)
    plt.xlabel("x1")
    plt.ylabel("x2")

    # Tight layout keeps labels from being cut off.
    plt.tight_layout()

    # Actually show the picture on the screen.
    plt.show()


def plot_decision_boundary(clf, X, y, title: str = "Decision Boundary"):
    """
    Draw the colored background that shows what the model predicts everywhere.
    Where the color changes is the "decision boundary" (the cut between classes).
    """
    # Find the smallest and largest x1 and x2 so we know how big to draw.
    # We add a little extra space (0.5) so points are not on the edge.
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

    # Make a grid of 200 by 200 points that covers the whole area.
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 200),
        np.linspace(y_min, y_max, 200),
    )

    # Turn the grid into a long list of (x1, x2) points so the model can read it.
    grid = np.c_[xx.ravel(), yy.ravel()]

    # Ask the model to predict 0 or 1 for every point on the grid.
    # Then reshape back to 200 by 200 so it fits the picture.
    Z = clf.predict(grid).reshape(xx.shape)

    # Make a new picture.
    plt.figure(figsize=(6, 5))

    # Draw a filled contour map: each class (0 or 1) gets a color.
    plt.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")

    # Draw the real data points on top so we can compare prediction vs reality.
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors="k", cmap="coolwarm")

    # Label things.
    plt.title(title)
    plt.xlabel("x1")
    plt.ylabel("x2")

    # Keep layout tidy and show it.
    plt.tight_layout()
    plt.show()
