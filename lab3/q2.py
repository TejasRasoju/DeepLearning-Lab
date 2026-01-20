import torch

x = torch.tensor([2.0, 4.0])
y = torch.tensor([20.0, 40.0])

lr = 0.001

w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)

for epoch in range(1, 3):
    y_pred = w * x + b
    loss = torch.mean((y_pred - y) ** 2)
    
    loss.backward()
    
    print(f"\nEpoch {epoch}")
    print("w.grad:", w.grad.item())
    print("b.grad:", b.grad.item())
    
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad
    
    print("Updated w:", w.item())
    print("Updated b:", b.item())
    
    w.grad.zero_()
    b.grad.zero_()
