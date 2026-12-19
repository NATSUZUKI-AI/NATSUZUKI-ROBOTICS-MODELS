import torch
import torch.nn as nn
x= torch.randn(1000, 2)
y = 3* x[:, 0:1] - 267*x[:, 1:2] + 567
model = nn.Linear(2, 1)
loss_fn = nn.MSELoss()
opt = torch.optim.SGD(model.parameters(), lr=0.05)
for step in range(1000):
    guess = model(x)
    loss = loss_fn(guess, y)
    opt.zero_grad()
    loss.backward()
    opt.step()

print(model.weight)
print(model.bias)
