# Pytorch-simple-uses

A collection of basic PyTorch programs for learning machine learning from scratch.
Each folder covers one concept, usually in two versions: a manual implementation (`*.py`)
and a PyTorch implementation (`*-NN.py`), both using the same data so they can be
compared side by side.

## Installation

Install PyTorch directly:

```bash
pip install torch
```

Or use the provided requirements file:

```bash
pip install -r requirements.txt
```

## Scripts

Run any script with `python <script path>`.

| Script | Description | Model | Loss / Optimizer | Iterations | Expected result |
|---|---|---|---|---|---|
| [`LearnPI/LearnPI.py`](LearnPI/LearnPI.py) | Learns the value of π from circle areas | `area = a * r²` | MSE / manual gradient descent (lr = 0.01) | 500 | `a ≈ 3.14` |
| [`LearnPI/LearnPI-NN.py`](LearnPI/LearnPI-NN.py) | Same as above, using a single neuron | `nn.Linear(1, 1, bias=False)` on `r²` | MSE / Adam (lr = 0.1) | 1000 | `weight ≈ 3.14` |
| [`LinearRegression/LinearRegression.py`](LinearRegression/LinearRegression.py) | Fits `y = 2x + 3` | `y = a * x + b` | MSE / manual gradient descent (lr = 0.01) | 5000 | `a ≈ 2`, `b ≈ 3` |
| [`LinearRegression/LinearRegression-NN.py`](LinearRegression/LinearRegression-NN.py) | Same as above, using a single neuron | `nn.Linear(1, 1)` | MSE / Adam (lr = 0.1) | 1000 | `weight ≈ 2`, `bias ≈ 3` |
