"""
_run_playground.py — this file runs the whole activity from the command line.

What it does:
1) Reads a few switches you type (like --mode classical).
2) Loads the dataset.
3) Shows the raw points.
4) Chooses which feature map to use (none vs sin/cos vs your own).
5) Builds a small pipeline:
   - scale the inputs,
   - maybe add features,
   - run logistic regression.
6) Trains the model and prints accuracy.
7) Draws the decision boundary so we can see the "cut".
"""

# argparse reads flags like --mode classical from the command line.
import argparse

# NumPy helps stack arrays for plotting later.
import numpy as np

# These are simple building blocks from scikit-learn.
from sklearn.pipeline import Pipeline                           # chains steps together
from sklearn.preprocessing import StandardScaler, FunctionTransformer  # scaling + custom feature step
from sklearn.linear_model import LogisticRegression             # the simple classifier we use

# Import our helper functions from the other files we wrote.
from _util import load_moons
from plotting import plot_dataset, plot_decision_boundary
import feature_maps as fmap


def build_pipeline(feature_map_func, C: float = 1.0, max_iter: int = 2000):
    """
    Make a small "pipeline" of steps.

    Steps:
      1) StandardScaler: makes inputs have mean 0 and nice size. This helps training.
      2) FunctionTransformer: optional; turns X into [x1, x2, sin(x1), ...] if we want.
      3) LogisticRegression: draws the separating boundary.

    C controls how "wiggly" the boundary can be.
    Smaller C = stronger rule to keep it simple.
    """
    # Start with scaling.
    steps = [("scaler", StandardScaler())]

    # If a feature map function is given, we add a step that applies it to the inputs.
    if feature_map_func is not None:
        steps.append(("featurizer", FunctionTransformer(feature_map_func, validate=True)))

    # Finally, add the classifier.
    steps.append(("clf", LogisticRegression(max_iter=max_iter, C=C)))

    # Make the actual Pipeline object so scikit-learn can run it.
    return Pipeline(steps)


def main():
    """
    Read user options, train a model, and draw the pictures.
    """
    # Set up what options we accept from the command line.
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["classical", "qinspired", "custom"], default="classical",
                        help="Which feature map to use.")
    parser.add_argument("--which", type=str, default="my_feature_map",
                        help="Function name in feature_maps.py when --mode=custom")
    parser.add_argument("--noise", type=float, default=0.20,
                        help="How messy the moons are (0.10 easier, 0.35 harder).")
    parser.add_argument("--C", type=float, default=1.0,
                        help="Inverse regularization (smaller => simpler boundary).")
    args = parser.parse_args()

    # Load the training and testing data.
    X_train, X_test, y_train, y_test = load_moons(noise=args.noise)

    # For the plots, we like to see all points together (train + test).
    X_all = np.vstack([X_train, X_test])
    y_all = np.hstack([y_train, y_test])

    # First picture: the raw data, so everyone sees the two moons.
    plot_dataset(X_all, y_all, title=f"Moons Dataset (noise={args.noise})")

    # Pick which feature map to use based on the --mode flag.
    if args.mode == "classical":
        feature_map = fmap.identity_feature_map           # no extra features
    elif args.mode == "qinspired":
        feature_map = fmap.quantum_inspired_feature_map   # sin/cos/squares/product
    else:  # custom mode
        # getattr looks up a function by name inside feature_maps.py
        feature_map = getattr(fmap, args.which)

    # Build the pipeline with our chosen feature map and C value.
    pipe = build_pipeline(feature_map_func=feature_map, C=args.C)

    # Train (fit) the model using the training data.
    pipe.fit(X_train, y_train)

    # Measure how well it does on the testing data.
    acc = pipe.score(X_test, y_test)
    print(f"[{args.mode}] Test accuracy: {acc:.3f} (noise={args.noise}, C={args.C})")

    # Second picture: the decision boundary (the colored regions and the cut).
    plot_decision_boundary(
        pipe, X_all, y_all,
        title=f"{args.mode} (acc={acc:.3f}, noise={args.noise}, C={args.C})"
    )


# This line means: only run main() when we execute this file directly,
# not when someone imports it from another file.
if __name__ == "__main__":
    main()
