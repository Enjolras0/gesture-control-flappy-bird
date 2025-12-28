import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split

# 加载数据
X = np.load("X.npy")
y = np.load("y.npy")

# 划分训练集 / 测试集（80/20）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 转为 Tensor
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

# 包装成 DataLoader
train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)


# 定义模型
class GestureNet(nn.Module):
    def __init__(self, input_size=126, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.net(x)


# 初始化模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GestureNet().to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

# 训练
EPOCHS = 20
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        preds = model(xb)
        loss = loss_fn(preds, yb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # 测试集评估
    model.eval()
    with torch.no_grad():
        test_preds = model(X_test.to(device))
        test_acc = (test_preds.argmax(dim=1) == y_test.to(device)).float().mean()

    print(f"Epoch {epoch + 1}/{EPOCHS} | Loss: {total_loss:.4f} | Test Acc: {test_acc:.4f}")

# 保存模型
torch.save(model.state_dict(), "gesture_model.pth")

