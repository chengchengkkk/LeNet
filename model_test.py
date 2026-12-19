from pathlib import Path
from matplotlib import font_manager
import torch
import torch.utils.data as Data
import matplotlib.pyplot as plt
from torchvision import transforms
from fashion_data import FashionMNIST
from model import LeNet



def test_data_process():
    test_data = FashionMNIST(root='./data',
                              train=False,
                              transform=transforms.Compose([transforms.Resize(size=28), transforms.ToTensor()]),
                              download=True)

    test_dataloader = Data.DataLoader(dataset=test_data,
                                       batch_size=20,  # 随机打乱后，取第一批的 20 张图片展示
                                       shuffle=True,
                                       num_workers=0)
    return test_dataloader


def show_predictions(images, predictions, labels):
    # 列表下标就是 FashionMNIST 的类别编号，例如 1 是裤子，9 是短靴。
    names = ["T恤", "裤子", "套头衫", "连衣裙", "外套",
             "凉鞋", "衬衫", "运动鞋", "包", "短靴"]
    chinese = "Microsoft YaHei" in {font.name for font in font_manager.fontManager.ttflist}
    font = "Microsoft YaHei" if chinese else "DejaVu Sans"
    if not chinese:
        names = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
                 "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
    fig, axes = plt.subplots(4, 5, figsize=(10, 8), constrained_layout=True)
    fig.suptitle("随机抽取 20 张测试图片    绿色表示预测正确，红色表示预测错误" if chinese
                 else "20 test images    Green = correct, red = incorrect",
                 fontfamily=font, fontsize=14)

    # axes.flat 按从左到右、从上到下的顺序遍历 20 个小图。
    for i, ax in enumerate(axes.flat):
        pred = predictions[i].item()
        true = labels[i].item()
        color = "green" if pred == true else "red"

        # images 的形状是 [20, 1, 28, 28]，取第 i 张图的第 0 个灰度通道。
        ax.imshow(images[i, 0], cmap="gray")
        title = (f"预测：{names[pred]}\n真实：{names[true]}" if chinese
                 else f"Pred: {names[pred]}\nTrue: {names[true]}")
        ax.set_title(title, color=color, fontfamily=font, fontsize=11)
        ax.axis("off")
    Path("results").mkdir(exist_ok=True)
    fig.savefig("results/predictions.png", dpi=140)
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def test_model_process(model, test_dataloader):
    # 设定测试所用到的设备，有GPU用GPU没有GPU用CPU
    device = "cuda" if torch.cuda.is_available() else 'cpu'

    # 将模型放入测试设备，设置为评估模式
    model = model.to(device)
    model.eval()

    # 初始化参数
    test_corrects = 0.0
    test_num = 0

    # 只进行前向传播计算，不计算梯度，从而节省内存，加快运行速度
    with torch.no_grad():
        for step, (test_data_x, test_data_y) in enumerate(test_dataloader):
            # 将特征放入到测试设备中
            test_data_x = test_data_x.to(device)
            # 将标签放入到测试设备中
            test_data_y = test_data_y.to(device)
            # 前向传播过程，输入为测试数据集，输出为对每个样本的预测值
            output = model(test_data_x)
            # 每张图取分数最高的类别编号
            pre_lab = torch.argmax(output, dim=1)

            # 只保留第一批用于画图，后续批次仍然参与准确率计算。
            if step == 0:
                images = test_data_x.cpu()
                predictions = pre_lab.cpu()
                labels = test_data_y.cpu()

            # 如果预测正确，则准确度test_corrects加1
            test_corrects += torch.sum(pre_lab == test_data_y)
            # 将所有的测试样本进行累加
            test_num += test_data_x.size(0)

    # 计算测试准确率
    test_acc = test_corrects.double().item() / test_num
    print(f"测试准确率 {int(test_corrects.item())}/{test_num} = {test_acc:.2%}")
    show_predictions(images, predictions, labels)


if __name__=="__main__":
    # 加载模型
    model = LeNet()
    model.load_state_dict(torch.load('best_model.pth', weights_only=True, map_location="cpu"))
    # 加载测试数据
    test_dataloader = test_data_process()
    # 加载模型测试的函数
    test_model_process(model, test_dataloader)
