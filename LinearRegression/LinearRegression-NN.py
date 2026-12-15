import torch
import torch.nn as nn

# Same hyperparameters as LinearRegression.py so both versions can be compared directly
LR = 0.01
STEPS = 5000

# Same data as the previous linear equation example (y = 2x + 3).
# nn.Linear expects input of shape (N, in_features), so we use shape (4, 1):
# 4 samples with 1 feature each.
x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
actual_y = torch.tensor([[5.0], [7.0], [9.0], [11.0]])

# Before: a = torch.tensor(0.0, requires_grad=True)
#         b = torch.tensor(0.0, requires_grad=True)
# Now: nn.Linear(1, 1) automatically creates "a" (weight) and "b" (bias)
# internally.
neuron = nn.Linear(1, 1)

# Start from the same values as LinearRegression.py (a = 0, b = 0) instead of
# random ones, so the output is identical every run and matches the manual version.
with torch.no_grad():
    neuron.weight.fill_(0.0)
    neuron.bias.fill_(0.0)

# Before: manually updating a and b using gradient descent
# Now: plain SGD does exactly the same update (param -= LR * grad).
# (To try something different, use torch.optim.Adam(..., lr=0.1) instead.)
optimizer = torch.optim.SGD(neuron.parameters(), lr=LR)

# Before: error = ((predicted_y - actual_y)**2).mean()
# Now: wrapped into a ready-to-use loss function.
loss_fn = nn.MSELoss()

for i in range(STEPS):
    # Before: predicted_y = a * x + b
    # Now: calling neuron(x) automatically calculates the equation internally.
    predicted_y = neuron(x)

    # Calculate the prediction error.
    error = loss_fn(predicted_y, actual_y)

    # Print before the update, same as LinearRegression.py
    if i % 50 == 0:
        print(
            f"Step {i:4d} | a = {neuron.weight.item():.4f} | "
            f"b = {neuron.bias.item():.4f} | Error = {error.item():.6f}"
        )

    # Before: manually updating parameters and resetting their gradients.
    # Now: these three lines handle everything automatically.
    optimizer.zero_grad()
    error.backward()
    optimizer.step()

print(f"\nResult: a = {neuron.weight.item():.4f}, b = {neuron.bias.item():.4f}")
