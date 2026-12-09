"""
M0 完成标志:MNIST CNN 训练脚本(目标准确率 > 98%)
用法:
    python train_mnist.py                # 默认 3 个 epoch,自动用 GPU(如果可用)
    python train_mnist.py --epochs 5     # 训练更久,准确率更高
依赖:torch, torchvision(conda 环境: conda install pytorch torchvision -c pytorch)
"""
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class CNN(nn.Module):
    """简单两层卷积 + 池化 + 全连接,在 MNIST 上轻松达到 99% 左右。"""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)   # 28x28 -> 28x28
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)  # 14x14 -> 14x14
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # -> 32x14x14
        x = self.pool(F.relu(self.conv2(x)))   # -> 64x7x7
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss_sum += F.cross_entropy(out, y, reduction="sum").item()
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)
    return loss_sum / total, correct / total * 100


def main():
    parser = argparse.ArgumentParser(description="MNIST CNN training")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data-dir", type=str, default="./data")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"[GPU] 使用 GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("[警告] GPU 不可用,将使用 CPU(torch.cuda.is_available() == False)")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_set = datasets.MNIST(args.data_dir, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(args.data_dir, train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_set, batch_size=512, shuffle=False, num_workers=2)

    model = CNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        for step, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            if step % 100 == 0:
                print(f"epoch {epoch}  step {step:3d}/{len(train_loader)}  loss {loss.item():.4f}")

        test_loss, acc = evaluate(model, test_loader, device)
        print(f"== epoch {epoch} 完成: test loss {test_loss:.4f}, 准确率 {acc:.2f}%")

    torch.save(model.state_dict(), "mnist_cnn.pt")
    print("模型已保存到 mnist_cnn.pt")


if __name__ == "__main__":
    main()
