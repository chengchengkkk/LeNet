import matplotlib.pyplot as plt
import torch
from PIL import Image
from torch.utils.data import DataLoader

from data_loader import make_loader, NAMES, RESULTS


def show_images(paths, labels, predictions=None):
    # AI补充：展示时直接按路径读取彩色照片，训练和预测仍用 28×28 灰度张量。
    testing = predictions is not None
    title = "测试集抽样  ·  绿色为正确，红色为错误" if testing else "训练样本  ·  图片上方为真实类别"
    fig, axes = plt.subplots(4, 5, figsize=(12, 9), constrained_layout=True)
    fig.suptitle(title, fontfamily="Microsoft YaHei", fontsize=15)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i >= len(paths):
            continue
        true = labels[i]
        text, color = NAMES[true], "#153950"
        if testing:
            pred = predictions[i]
            color = "#06734e" if pred == true else "#c73735"
            text = f"预测 {NAMES[pred]}  ·  真实 {NAMES[true]}"
        # AI补充：保留照片长宽比，不把细长的设备强行拉成正方形。
        with Image.open(paths[i]) as photo:
            ax.imshow(photo.convert("RGB"), interpolation="lanczos")
        ax.set_title(text, color=color, fontfamily="Microsoft YaHei", fontsize=10)
    RESULTS.mkdir(exist_ok=True)
    file = "predictions.png" if testing else "train_samples.png"
    fig.savefig(RESULTS / file, dpi=220)
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def save_comparison(dataset, indices):
    # AI补充：每个类别取一个例子，上排是彩色裁剪图，下排是模型实际收到的输入。
    fig, axes = plt.subplots(2, len(NAMES), figsize=(9, 6), constrained_layout=True)
    for label, name in enumerate(NAMES):
        i = next((i for i in indices if dataset.targets[i] == label), dataset.targets.index(label))
        path, _ = dataset.samples[i]
        tensor, _ = dataset[i]
        with Image.open(path) as photo:
            axes[0, label].imshow(photo.convert("RGB"), interpolation="lanczos")
            axes[0, label].set_title(f"{name}  ·  原图 {photo.width}×{photo.height}",
                                     fontfamily="Microsoft YaHei")
        axes[1, label].imshow(tensor[0] * 0.5 + 0.5, cmap="gray", vmin=0, vmax=1,
                              interpolation="nearest")
        axes[1, label].set_title("LeNet 输入  ·  28×28", fontfamily="Microsoft YaHei")
    for ax in axes.flat:
        ax.axis("off")
    RESULTS.mkdir(exist_ok=True)
    fig.savefig(RESULTS / "input_comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    torch.manual_seed(17)
    dataset = make_loader("train", batch_size=32).dataset
    # AI补充：沿用原来的随机批次，先抽取图片编号，才能同时找到原图路径和标签。
    batches = DataLoader(range(len(dataset)), batch_size=32, shuffle=True)
    indices = next(iter(batches))[:20].tolist()
    paths = [dataset.samples[i][0] for i in indices]
    labels = [dataset.targets[i] for i in indices]
    print("单张网络输入形状", dataset[indices[0]][0].shape)
    print("前 20 张的标签", labels)
    save_comparison(dataset, indices)
    show_images(paths, labels)
