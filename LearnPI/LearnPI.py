import torch

# Training data
r = torch.tensor([1.0, 2.0, 3.0, 4.0])
actual_area = torch.tensor([3.14, 12.56, 28.26, 50.24])

# Initial parameter
a = torch.tensor(1.0, requires_grad=True)

# Learning process (manual gradient descent)
for i in range(500):
    predicted_area = a * r**2
    error = ((predicted_area - actual_area)**2).mean()

    # Print every 10 steps (before the update, so a, error and the
    # prediction all come from the same moment)
    if i % 10 == 0:
        print(
            f"Step {i:3d} | "
            f"a = {a.item():.6f} | "
            f"Error = {error.item():.6f} | "
            f"Predicted area = {predicted_area.tolist()}"
        )

    error.backward()

    with torch.no_grad():
        a -= 0.01 * a.grad
        a.grad.zero_()

print("\nResult:", a.item())
