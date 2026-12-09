import torch

# Sample data (x, y) that follows the actual equation y = 2x + 3
x = torch.tensor([1.0, 2.0, 3.0, 4.0])
actual_y = torch.tensor([5.0, 7.0, 9.0, 11.0])

# Two unknown parameters to be discovered, starting from initial guesses
a = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

# Learning process (manual gradient descent)
for i in range(5000):
    predicted_y = a * x + b             # Prediction equation
    error = ((predicted_y - actual_y)**2).mean()

    error.backward()                    # PyTorch calculates gradients for BOTH parameters simultaneously

    with torch.no_grad():
        a -= 0.01 * a.grad
        b -= 0.01 * b.grad
        a.grad.zero_()
        b.grad.zero_()

    if i % 50 == 0:
        print(f"Step {i:3d} | a = {a.item():.4f} | b = {b.item():.4f} | Error = {error.item():.6f}")

print(f"\nResult: a = {a.item():.4f}, b = {b.item():.4f}")