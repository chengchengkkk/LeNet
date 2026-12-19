import argparse
from pathlib import Path

import copy
import time

import torch
from fashion_data import FashionMNIST
from torchvision import transforms
import torch.utils.data as Data
import numpy as np
import matplotlib.pyplot as plt
from model import LeNet
import torch.nn as nn
import pandas as pd

 # 第一步：加载数据集
def train_val_data_process():
    train_data = FashionMNIST(root='./data',
                              train=True,
                              transform=transforms.Compose([transforms.Resize(size=28), transforms.ToTensor()]),
                              download=True)
  # 第二步：划分训练集和验证集
    train_data, val_data = Data.random_split(train_data, [round(0.8*len(train_data)), round(0.2*len(train_data))])
    train_dataloader = Data.DataLoader(dataset=train_data,# 第三步：创建训练集数据加载器
                                       batch_size=32,
                                       shuffle=True,
                                       num_workers=2)
  # 第四步：创建验证集数据加载器
    val_dataloader = Data.DataLoader(dataset=val_data,
                                       batch_size=32,
                                       shuffle=True,
                                       num_workers=2)
# 第五步：返回两个数据加载器
    return train_dataloader, val_dataloader


def train_model_process(model, train_dataloader, val_dataloader, num_epochs):
    # 设定训练所用到的设备，有GPU用GPU没有GPU用CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 将模型放入到训练设备中，这一步可以放在optimizer之前，就是先移动模型，再创建优化器
    model = model.to(device)
    # 使用Adam优化器，学习率为0.001
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    # 损失函数为交叉熵函数
    criterion = nn.CrossEntropyLoss()
    # 复制当前模型的参数
    best_model_wts = copy.deepcopy(model.state_dict())

    # 初始化参数
    # 最高准确度
    best_acc = 0.0
    # 训练集损失列表
    train_loss_all = []
    # 验证集损失列表
    val_loss_all = []
    # 训练集准确度列表
    train_acc_all = []
    # 验证集准确度列表
    val_acc_all = []
    # 当前时间
    since = time.time()

    for epoch in range(num_epochs):
        print("Epoch {}/{}".format(epoch, num_epochs-1))
        print("-"*10)

        # 初始化参数
        # 训练集损失函数
        train_loss = 0.0
        # 训练集准确度
        train_corrects = 0
        # 验证集损失函数
        val_loss = 0.0
        # 验证集准确度
        val_corrects = 0
        # 训练集样本数量
        train_num = 0
        # 验证集样本数量
        val_num = 0

        # 对每一个mini-batch训练和计算，b-x的意思是32张图片，b_y意思是32张图片对应的正确答案，训练模型
        for step, (b_x, b_y) in enumerate(train_dataloader):
            # 将特征放入到训练设备中
            b_x = b_x.to(device)
            # 将标签放入到训练设备中
            b_y = b_y.to(device)
            # 设置模型为训练模式
            model.train()
            

            # 前向传播过程，输入为一个batch，输出为一个batch中对应的预测
            # AI补充：model(b_x) 调用 LeNet 的 forward()。output[i] 是第 i 张图的 10 个原始分数（logits）。
            # AI补充：想看每个类别的概率，可用 torch.softmax(output, dim=1)。计算交叉熵时直接传入原始分数。
            output = model(b_x)#你可以将它理解成一个32行10列的矩阵。每一行代表一张图片。每一列代表一个服饰类别。 每个元素代表模型对某个类别给出的原始分数。# 输入[32,1,28,28]，输出[32,10]
            # 查找每一行中最大值对应的行标，意思是沿着类别所在的维度，找出每一行最大值的下标。[0.1, 0.8, 0.2, 0.3]  ───►  1  得到的是一个32个数字的列表？？？pre_lab = tensor([0, 1, 3, 9])
            # AI补充：dim=1 表示在每一行里找最大分数的列下标。pre_lab 是形状为 [32] 的一维张量，每张图对应一个预测类别编号。
            pre_lab = torch.argmax(output, dim=1)
            # 计算每一个batch的损失函数 # 计算当前32张验证图片的平均交叉熵损失   b_y = tensor([0, 1, 2, 9])
            # AI补充：这里用的是训练图片。b_y 也是形状为 [32] 的一维张量，b_y[i] 指定第 i 张图的真实类别。
            # AI补充：沿用上面的 4 张图示例，第 3 张图预测为 3，真实标签为 2。算损失时取第 2 列（从 0 开始）的概率。
            # AI补充：若真实类别的概率为 0.10，这张图的交叉熵就是 -ln(0.10) ≈ 2.3026。
            # AI补充：criterion 默认将 32 张图各自的交叉熵求平均，得到一个标量 loss。pre_lab 只用于统计准确率。
            loss = criterion(output, b_y)

            # 将梯度初始化为0
            # AI补充：清除上一批的梯度，保留模型已经学到的权重。
            optimizer.zero_grad()
            # 反向传播计算
            # AI补充：从本批平均损失反向求导，把各参数的梯度存入对应的 .grad 中。
            loss.backward()
            # 根据网络反向传播的梯度信息来更新网络的参数，以起到降低loss函数计算值的作用
            # AI补充：Adam 根据梯度更新权重和偏置。下一批图片会用更新后的参数做预测。
            optimizer.step()
            # 对损失函数进行累加 # 累加当前批次的损失总和，上面球的是平均，也就是32个图片的平均loss，*size得到一批图片32张的总损失
            # AI补充：loss.item() 取出本批平均损失，乘以实际批量 b_x.size(0) 还原本批总损失。
            train_loss += loss.item() * b_x.size(0)
            # 如果预测正确，则准确度train_corrects加1  # 累加当前批次预测正确的图片数量
            # AI补充：例如预测 [0, 1, 3, 9] 和真实标签 [0, 1, 2, 9] 逐一比较，4 张中有 3 张正确，累计正确数加 3。
            train_corrects += torch.sum(pre_lab == b_y.data) 
            # 当前用于训练的样本数量# 累加已经验证的图片数量
            # AI补充：train_num 统计本轮已处理的训练图片数。每批加 32，处理完 1500 批后为 48000。
            train_num += b_x.size(0)
        #验证模型    
        for step, (b_x, b_y) in enumerate(val_dataloader):
            # 将特征放入到验证设备中
            b_x = b_x.to(device)
            # 将标签放入到验证设备中
            b_y = b_y.to(device)
            # 设置模型为评估模式
            model.eval()
            # 前向传播过程，输入为一个batch，输出为一个batch中对应的预测
            output = model(b_x)
            # 查找每一行中最大值对应的行标
            pre_lab = torch.argmax(output, dim=1)
            # 计算每一个batch的损失函数
            loss = criterion(output, b_y)


            # 对损失函数进行累加，假设当前一批32张图片的平均 Loss 为0.4。那么这32张图片的损失总和为：0.4*32=12.8
            val_loss += loss.item() * b_x.size(0)
           # 统计本批验证图片中预测正确的数量，并累加，将网络的预测类别和正确答案逐个比较。
            #假设32张图片中有28张预测正确，那么val_corrects += 28
            val_corrects += torch.sum(pre_lab == b_y.data)
            # 当前用于验证的样本数量
            val_num += b_x.size(0)
   # ============== 当前一轮训练和验证全部结束 ==============
        # 计算并保存每一次迭代的loss值和准确率
        # 计算并保存训练集的loss值# 计算本轮平均训练损失，并加入历史记录
        # AI补充：每轮只追加一个值。将 1500 批的损失总和除以 48000，得到本轮每张训练图片的平均损失。
        train_loss_all.append(train_loss / train_num)
        # 计算并保存训练集的准确率# 计算本轮训练准确率，并加入历史记录
        # AI补充：本轮训练准确率 = 累计预测正确的训练图片数 / 48000。例如 41280 / 48000 = 0.86，即 86%。
        train_acc_all.append(train_corrects.double().item() / train_num)

        # 计算并保存验证集的loss值# 计算本轮平均验证损失
        val_loss_all.append(val_loss / val_num)
        # 计算并保存验证集的准确率# 计算本轮验证准确率
        val_acc_all.append(val_corrects.double().item() / val_num)
  # 打印本轮训练结果，[-1]表示取列表中最新的数据
        print("{} train loss:{:.4f} train acc: {:.4f}".format(epoch, train_loss_all[-1], train_acc_all[-1]))
        print("{} val loss:{:.4f} val acc: {:.4f}".format(epoch, val_loss_all[-1], val_acc_all[-1]))   # 打印本轮验证结果
 # 判断当前验证准确率是否超过历史最高准确率
        if val_acc_all[-1] > best_acc:
            # 保存当前最高准确度# 更新历史最高验证准确率
            best_acc = val_acc_all[-1]
            # 保存当前最高准确度的模型参数
            best_model_wts = copy.deepcopy(model.state_dict())
# ================= 全部20轮训练结束 =================
        # 计算训练和验证的耗时
        time_use = time.time() - since
        print("训练和验证耗费的时间{:.0f}m{:.0f}s".format(time_use//60, time_use%60))

    # 选择最优参数，保存最优参数的模型
    torch.save(best_model_wts, "best_model.pth")

    train_process = pd.DataFrame(data={"epoch":range(num_epochs),
                                       "train_loss_all":train_loss_all,
                                       "val_loss_all":val_loss_all,
                                       "train_acc_all":train_acc_all,
                                       "val_acc_all":val_acc_all,})

    return train_process


def matplot_acc_loss(train_process):
    # 显示每一次迭代后的训练集和验证集的损失函数和准确率
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_process['epoch'], train_process.train_loss_all, "ro-", label="Train loss")
    plt.plot(train_process['epoch'], train_process.val_loss_all, "bs-", label="Val loss")
    plt.legend()
    plt.xlabel("epoch")
    plt.ylabel("Loss")
    plt.subplot(1, 2, 2)
    plt.plot(train_process['epoch'], train_process.train_acc_all, "ro-", label="Train acc")
    plt.plot(train_process['epoch'], train_process.val_acc_all, "bs-", label="Val acc")
    plt.xlabel("epoch")
    plt.ylabel("acc")
    plt.legend()
    Path("results").mkdir(exist_ok=True)
    train_process.to_csv("results/history.csv", index=False)
    plt.savefig("results/curves.png", dpi=150, bbox_inches="tight")
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs 至少为 1")
    # 加载需要的模型
    LeNet = LeNet()
    # 加载数据集
    train_data, val_data = train_val_data_process() 
    # print("训练集图片数量：", len(train_data.dataset))
    # print("验证集图片数量：", len(val_data.dataset))

    # print("训练集批次数量：", len(train_data))
    # print("验证集批次数量：", len(val_data))
    # b_x, b_y = next(iter(train_data))
    # print("一批图片的形状：", b_x.shape)
    # print("一批标签的形状：", b_y.shape)
    # print("这批图片的标签：", b_y)
    # raise SystemExit  # 临时停止程序，避免开始20轮训练
    
    # 利用现有的模型进行模型的训练
    train_process = train_model_process(LeNet, train_data, val_data, num_epochs=args.epochs)
    matplot_acc_loss(train_process)