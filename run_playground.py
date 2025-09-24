"""
run_playground.py — main script.

This connects everything:
1. Reads options from the command line.
2. Loads the dataset.
3. Shows the raw data.
4. Chooses the feature map.
5. Builds the pipeline.
6. Trains and tests the model.
7. Shows accuracy and plots the boundary.
"""

# TODO: import argparse
# TODO: import numpy as np
# TODO: import Pipeline, StandardScaler, FunctionTransformer, LogisticRegression
# TODO: import load_moons from _util
# TODO: import plot_dataset, plot_decision_boundary from plotting
# TODO: import feature_maps as fmap

def build_pipeline(feature_map_func, C: float = 1.0, max_iter: int = 2000):
    """Make a pipeline with scaling, optional feature map, and logistic regression."""
    # TODO: start with [("scaler", StandardScaler())]
    # TODO: if feature_map_func is not None, add FunctionTransformer step
    # TODO: add LogisticRegression with max_iter and C
    # TODO: return the Pipeline
    pass

def main():
    """Main program flow."""
    # TODO: set up argparse with --mode, --which, --noise, --C
    # TODO: parse arguments
    # TODO: load moons dataset
    # TODO: combine train and test for plotting
    # TODO: plot the raw dataset
    # TODO: choose the right feature map
    # TODO: build pipeline, fit, score
    # TODO: print accuracy
    # TODO: plot decision boundary
    pass

# TODO: run main() only if file is executed directly
