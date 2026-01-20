import torch

# Define variables
a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)

# Forward pass
x = 2*a + 3*b
y = 5*a*a + 3*b*b*b
z = 2*x + 3*y

# Backward pass
z.backward()

print("dz/da (PyTorch):", a.grad.item())
print("dz/da (Analytical):", 4 + 30*a.item())
