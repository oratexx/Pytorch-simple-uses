import torch
import torch.nn as nn

# Fixed seed so the random initial weights (and the output) are the same every run
torch.manual_seed(0)

# Training data (r is squared first as input, then reshaped
# into a list of lists because nn.Linear requires this format)
r = torch.tensor([1.0, 2.0, 3.0, 4.0])
squared_r = (r ** 2).reshape(-1, 1)
actual_area = torch.tensor([3.14, 12.56, 28.26, 50.24]).reshape(-1, 1)

# 1 neuron, bias disabled because the area formula is a = π * r²
# (without an additional constant)
neuron = nn.Linear(1, 1, bias=False)

optimizer = torch.optim.Adam(neuron.parameters(), lr=0.1)
loss_fn = nn.MSELoss()

# Learning process (using PyTorch's built-in Adam optimizer)
for i in range(1000):
    predicted_area = neuron(squared_r)
    error = loss_fn(predicted_area, actual_area)

    optimizer.zero_grad()
    error.backward()
    optimizer.step()

    if i % 100 == 0:
        print(f"Step {i:4d} | Error = {error.item():.6f}")

print("\nResult:", neuron.weight.item())
