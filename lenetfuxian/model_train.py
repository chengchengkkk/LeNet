import argparse
import copy
import time

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn

from data_loader import make_loader, RESULTS, WEIGHTS
from model import LeNet


def train_val_data_process():
    train_dataloader = make_loader("train", batch_size=32)
    val_dataloader = make_loader("val", batch_size=32)
    return train_dataloader, val_dataloader


def train_model_process(model, train_dataloader, val_dataloader, num_epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    best_acc = -1.0
    history = []
    since = time.time()
    print("设备", device, "训练图片", len(train_dataloader.dataset),
          "验证图片", len(val_dataloader.dataset))

    for epoch in range(1, num_epochs + 1):
        train_loss, train_corrects, train_num = 0.0, 0, 0
        val_loss, val_corrects, val_num = 0.0, 0, 0

        model.train()
        for b_x, b_y in train_dataloader:
            b_x, b_y = b_x.to(device), b_y.to(device)
            # AI补充：一整批输入 [32, 1, 28, 28]，输出 [32, 3]。
            output = model(b_x)
            pre_lab = torch.argmax(output, dim=1)
            # AI补充：用原始分数计算交叉熵，pre_lab 只用来统计正确数。
            loss = criterion(output, b_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # AI补充：1219 张分成 38 个整批和最后 3 张，因此用实际批量加权。
            train_loss += loss.item() * b_x.size(0)
            train_corrects += (pre_lab == b_y).sum().item()
            train_num += b_x.size(0)

        model.eval()
        # AI补充：验证时只做预测和统计，模型参数保持不变。
        with torch.no_grad():
            for b_x, b_y in val_dataloader:
                b_x, b_y = b_x.to(device), b_y.to(device)
                output = model(b_x)
                pre_lab = torch.argmax(output, dim=1)
                loss = criterion(output, b_y)
                val_loss += loss.item() * b_x.size(0)
                val_corrects += (pre_lab == b_y).sum().item()
                val_num += b_x.size(0)

        train_acc, val_acc = train_corrects / train_num, val_corrects / val_num
        history.append(dict(epoch=epoch, train_loss_all=train_loss/train_num,
                            val_loss_all=val_loss/val_num, train_acc_all=train_acc,
                            val_acc_all=val_acc))
        print(f"第 {epoch:02d}/{num_epochs} 轮  训练损失 {train_loss/train_num:.4f}"
              f"  准确率 {train_acc:.2%}  验证损失 {val_loss/val_num:.4f}"
              f"  准确率 {val_acc:.2%}", flush=True)
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_model_wts = copy.deepcopy(model.state_dict())

    # AI补充：仅在本项目的 results 文件夹中保存电力设备模型。
    RESULTS.mkdir(exist_ok=True)
    torch.save(best_model_wts, WEIGHTS)
    train_process = pd.DataFrame(history)
    train_process.to_csv(RESULTS / "history.csv", index=False)
    print(f"最佳验证准确率 {best_acc:.2%}，第 {best_epoch} 轮，耗时 {time.time()-since:.1f} 秒")
    print("权重已保存至", WEIGHTS)
    return train_process


def matplot_acc_loss(train_process):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, metric, title in zip(axes, ["loss", "acc"], ["Cross-entropy loss", "Accuracy"]):
        for part, label in [("train", "Training"), ("val", "Validation")]:
            ax.plot(train_process.epoch, train_process[f"{part}_{metric}_all"],
                    marker="o", markersize=4, label=label)
        ax.set(xlabel="Epoch", ylabel=title)
        ax.grid(alpha=0.2)
        ax.legend()
    fig.savefig(RESULTS / "curves.png", dpi=150)
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs 至少为 1")
    torch.manual_seed(17)
    model = LeNet()
    train_data, val_data = train_val_data_process()
    train_process = train_model_process(model, train_data, val_data, num_epochs=args.epochs)
    matplot_acc_loss(train_process)
