# M0:MNIST CNN 训练

深度学习学习路线 M0 阶段的完成标志:在服务器上用 CNN 训练 MNIST,准确率 > 98%。

## 环境

- Python 3.11(conda 环境 `dl`)
- PyTorch + torchvision(CUDA 版,GPU 训练)

## 运行

```bash
python train_mnist.py --epochs 3
```

- 自动检测 GPU,不可用时回退 CPU 并警告
- 首次运行自动下载 MNIST 到 `./data/`

## 结果

| Epoch | Test 准确率 |
|---|---|
| 1 | (训练后填写) |
| 3 | (训练后填写) |

最终模型保存为 `mnist_cnn.pt`。

## 模型结构

两层卷积(32→64 通道)+ MaxPool + 两层全连接,约 22 万参数,Adam 优化器,lr=1e-3。

## 学到的笔记

(可选:把 M0 期间踩的坑和解决方法记录在这里,如 torch.cuda.is_available() 为 False 的排查、tmux 用法等)
