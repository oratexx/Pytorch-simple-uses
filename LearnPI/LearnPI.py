import torch

# Hyperparameters
# Note: for this data the largest stable learning rate is 2 / 177 ≈ 0.0113,
# so lr = 0.01 is close to the limit. `a` swings back and forth around the
# answer while it converges instead of approaching it smoothly.
LR = 0.01
STEPS = 500

# Training data (the areas were computed with π ≈ 3.14,
# so that is the constant the model will recover)
r = torch.tensor([1.0, 2.0, 3.0, 4.0])
actual_area = torch.tensor([3.14, 12.56, 28.26, 50.24])

# Initial parameter
a = torch.tensor(1.0, requires_grad=True)

# Learning process (manual gradient descent)
for i in range(STEPS):
    predicted_area = a * r**2
    error = ((predicted_area - actual_area)**2).mean()

    # Print before the update, so a and error come from the same moment
    if i % 10 == 0:
        print(f"Step {i:3d} | a = {a.item():.6f} | Error = {error.item():.6f}")

    error.backward()

    with torch.no_grad():
        a -= LR * a.grad
        a.grad.zero_()

print("\nResult:", a.item())
