# qml-torch-activity-one

A beginner-friendly activity to understand how adding **curvy features** (like sine and cosine) can help a simple machine learning model train better.  

We use the classic **two moons dataset**. First, we train a simple logistic regression model on the raw inputs (`x1`, `x2`). Then, we add extra features (`sin`, `cos`, squares, interaction terms) and see how the boundary improves.

This builds intuition for **QML Torch** later on: just like we hand-added sine and cosine here, quantum circuits can create richer feature maps automatically.

---

## 📖 Table of Contents

1. [What you will learn](#what-you-will-learn)  
2. [Why this matters](#why-this-matters)  
3. [Setup in VS Code](#setup-in-vs-code)  
4. [Repository layout](#repository-layout)  
5. [Step-by-step coding tasks (TODOs)](#step-by-step-coding-tasks-todos)  
6. [Running the program](#running-the-program)  
7. [Teaching script (what to say to your group)](#teaching-script-what-to-say-to-your-group)  
8. [Optional extensions](#optional-extensions)  

---

## What you will learn

- How to load and visualize the **moons dataset**.  
- Why a basic model (logistic regression) struggles with curved shapes.  
- How adding `sin`, `cos`, and polynomial features lets the model fit curves.  
- How to compare models with **decision boundary plots** and **accuracy bars**.  
- The intuition behind **feature maps**, which connects to quantum ML later.

---

## Why this matters

- **Logistic regression** is like drawing a straight line to separate two groups.  
- The moons dataset is **curvy** — a straight line will never separate them perfectly.  
- By adding features like `sin(x1)` and `cos(x2)`, we give the model new “views” of the data.  
- The model still draws a straight line, but in the higher-dimensional space it looks curved when projected back down.  
- This is exactly what feature maps (and later quantum feature maps) are about.

---

## Setup in VS Code

1. Open **VS Code**.  
2. Clone this repository:
   - Press `Ctrl+Shift+P` (Windows/Linux) or `Cmd+Shift+P` (macOS).  
   - Type **Git: Clone** and press Enter.  
   - Paste the repo URL (e.g. `https://github.com/simransummermalik/qml-torch-activity-one`).  
3. Open the project folder in VS Code.  
4. Open a terminal (**Terminal → New Terminal**).  
5. Create and activate a virtual environment:

   **Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1

   **macOS/Linux:**
   ```comand prompt
   python3 -m venv .venv
   source .venv/bin/activate

   Install the required packages:

pip install -r starter/requirements.txt

Repository layout
qml-torch-activity-one/
├─ starter/                 # YOU code here by filling TODOs
│  └─ src/
│     ├─ _util.py           # makes dataset
│     ├─ plotting.py        # draws plots
│     ├─ feature_maps.py    # adds sine, cosine, squares, etc.
│     └─ run_playground.py  # main script
└─ answer_key/              # completed solution with line-by-line comments


starter/ is where participants work.

answer_key/ is for instructors or checking at the end.

Step-by-step coding tasks (TODOs)

You will complete four files inside starter/src/. Each file has explicit TODOs. Follow them in this order:

1. _util.py — makes the dataset

TODO: import make_moons from sklearn.datasets.

TODO: import train_test_split from sklearn.model_selection.

TODO: define load_moons(test_size=0.30, noise=0.20, random_state=42).

TODO: call make_moons(n_samples=300, noise=noise, random_state=0).

TODO: split using train_test_split.

TODO: return X_train, X_test, y_train, y_test.

2. plotting.py — draws plots

TODO: import numpy and matplotlib.pyplot.

TODO: define plot_dataset(X, y, title):

Scatter plot of points colored by y.

Add title and axis labels.

TODO: define plot_decision_boundary(clf, X, y, title):

Make a grid with np.meshgrid.

Predict on grid with clf.predict.

Draw filled contour plot + original points.

3. feature_maps.py — adds features

TODO: import numpy.

TODO: define identity_feature_map(X) → returns just x1, x2.

TODO: define quantum_inspired_feature_map(X) → returns:

x1, x2

np.sin(x1)

np.cos(x2)

x1 * x2

x1**2, x2**2

TODO: define my_feature_map(X) → keep x1, x2, add your own feature (e.g. np.sin(1.5*x1) + np.cos(0.5*x2)).

4. run_playground.py — main script

TODO: import argparse, numpy.

TODO: import Pipeline, StandardScaler, FunctionTransformer, LogisticRegression.

TODO: import load_moons, plot_dataset, plot_decision_boundary, feature_maps.

TODO: define build_pipeline(feature_map_func, C=1.0, max_iter=2000):

Add StandardScaler.

If a feature map is given, add it with FunctionTransformer.

Add LogisticRegression.

TODO: define main():

Parse args: --mode, --which, --noise, --C.

Load data with load_moons.

Plot raw dataset.

Pick feature map (identity, quantum_inspired, or custom).

Build pipeline, fit, print accuracy.

Plot decision boundary.

TODO: run main() only if file is executed directly.

Running the program

Run these commands from inside starter/:

Classical baseline (straight boundary):

python src/run_playground.py --mode classical


Quantum-inspired (curvy boundary with sine and cosine):

python src/run_playground.py --mode qinspired


Custom (your own feature map):

python src/run_playground.py --mode custom --which my_feature_map


Extra options:

Change dataset noise (harder/easier):

python src/run_playground.py --mode classical --noise 0.35


Change model regularization:

python src/run_playground.py --mode qinspired --C 0.3


