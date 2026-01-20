import torch
import torch.nn as nn
import matplotlib.pyplot as plt

X = torch.tensor([
    [3.0, 8.0],
    [4.0, 5.0],
    [5.0, 7.0],
    [6.0, 3.0],
    [2.0, 1.0]
])

Y = torch.tensor([
    [-3.7],
    [3.5],
    [2.5],
    [11.5],
    [5.7]
])

model = nn.Linear(2, 1)

criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

epochs = 1000
loss_list = []

for epoch in range(epochs):
    y_pred = model(X)
    loss = criterion(y_pred, Y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    loss_list.append(loss.item())

plt.plot(loss_list)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Epoch vs Loss (Multiple Linear Regression)")
plt.show()

print("Weights:", model.weight.data)
print("Bias:", model.bias.data)

test_point = torch.tensor([[3.0, 2.0]])
prediction = model(test_point)

print("Prediction for X1=3, X2=2:", prediction.item())
