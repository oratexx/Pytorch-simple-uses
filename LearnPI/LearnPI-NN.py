import torch
import torch.nn as nn

# Same hyperparameters as LearnPI.py so both versions can be compared directly
LR = 0.01
STEPS = 500

# Training data. nn.Linear expects input of shape (N, in_features),
# so we use shape (4, 1): 4 samples with 1 feature each.
# r is squared first so the model only has to learn: area = a * r²
r = torch.tensor([1.0, 2.0, 3.0, 4.0])
squared_r = (r ** 2).reshape(-1, 1)
actual_area = torch.tensor([3.14, 12.56, 28.26, 50.24]).reshape(-1, 1)

# 1 neuron, bias disabled because the area formula is a = π * r²
# (without an additional constant)
neuron = nn.Linear(1, 1, bias=False)

# Start from the same value as LearnPI.py (a = 1.0) instead of a random one,
# so the output is identical every run and matches the manual version.
with torch.no_grad():
    neuron.weight.fill_(1.0)

# Plain SGD does exactly the same update as the manual version: a -= LR * grad
# (To try something different, use torch.optim.Adam(..., lr=0.1) instead.)
optimizer = torch.optim.SGD(neuron.parameters(), lr=LR)
loss_fn = nn.MSELoss()

# Learning process (using PyTorch's built-in optimizer)
for i in range(STEPS):
    predicted_area = neuron(squared_r)
    error = loss_fn(predicted_area, actual_area)

    # Print before the update, same as LearnPI.py
    if i % 10 == 0:
        print(f"Step {i:3d} | a = {neuron.weight.item():.6f} | Error = {error.item():.6f}")

    optimizer.zero_grad()
    error.backward()
    optimizer.step()

print("\nResult:", neuron.weight.item())
