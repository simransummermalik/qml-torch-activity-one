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
