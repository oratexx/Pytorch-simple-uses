import torch
import torch.nn as nn

# Same data as the previous linear equation example (y = 2x + 3),
# but now reshaped into lists of lists because nn.Linear requires this format.
x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
actual_y = torch.tensor([[5.0], [7.0], [9.0], [11.0]])

# Before: a = torch.tensor(0.0, requires_grad=True)
#         b = torch.tensor(0.0, requires_grad=True)
# Now: nn.Linear(1, 1) automatically creates "a" (weight) and "b" (bias)
# internally.
neuron = nn.Linear(1, 1)

# Before: manually updating a and b using gradient descent
# Now: the Adam optimizer handles all parameter updates automatically.
optimizer = torch.optim.Adam(neuron.parameters(), lr=0.1)

# Before: error = ((predicted_y - actual_y)**2).mean()
# Now: wrapped into a ready-to-use loss function.
loss_fn = nn.MSELoss()

for i in range(1000):
    # Before: predicted_y = a * x + b
    # Now: calling neuron(x) automatically calculates the equation internally.
    predicted_y = neuron(x)

    # Calculate the prediction error.
    error = loss_fn(predicted_y, actual_y)

    # Before: manually updating parameters and resetting their gradients.
    # Now: these three lines handle everything automatically.
    optimizer.zero_grad()
    error.backward()
    optimizer.step()

    if i % 100 == 0:
        print(f"Step {i:4d} | Error = {error.item():.6f}")

# Before: print(a.item()), print(b.item())
print("\nWeight (a):", neuron.weight.item())
print("Bias (b):", neuron.bias.item())
