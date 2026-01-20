import torch
import matplotlib.pyplot as plt

# Given data
x = torch.tensor([5.0, 7.0, 12.0, 16.0, 20.0])
y = torch.tensor([40.0, 120.0, 180.0, 210.0, 240.0])

learning_rate = torch.tensor(0.001)

class RegressionModel:
    def __init__(self):
        self.w = torch.tensor(1.0, requires_grad=True)
        self.b = torch.tensor(1.0, requires_grad=True)
    
    def forward(self, x):
        return self.w * x + self.b
    
    def criterion(self, y, yp):
        return (yp - y) ** 2
    
    def update(self):
        self.w -= learning_rate * self.w.grad
        self.b -= learning_rate * self.b.grad
    
    def reset_grad(self):
        self.w.grad.zero_()
        self.b.grad.zero_()

model = RegressionModel()

loss_list = []
epochs = 100

for epoch in range(epochs):
    loss = 0.0
    
    for i in range(len(x)):
        y_pred = model.forward(x[i])
        loss += model.criterion(y[i], y_pred)
    
    loss = loss / len(x)
    loss_list.append(loss.item())
    
    loss.backward()
    
    with torch.no_grad():
        model.update()
    
    model.reset_grad()
    
    print(f"Epoch {epoch+1}: w={model.w.item():.4f}, b={model.b.item():.4f}, loss={loss.item():.4f}")

plt.plot(range(epochs), loss_list)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Epoch vs Loss")
plt.show()
