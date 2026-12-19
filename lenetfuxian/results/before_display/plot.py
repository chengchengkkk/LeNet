import matplotlib.pyplot as plt
import torch

from data_loader import make_loader, NAMES, RESULTS


def show_images(images, labels, predictions=None):
    # AI补充：显示网络实际看到的灰度图，反归一化后亮度范围恢复到 0～1。
    testing = predictions is not None
    title = "测试集抽样  ·  绿色为正确，红色为错误" if testing else "训练样本  ·  图片上方为真实类别"
    fig, axes = plt.subplots(4, 5, figsize=(10, 9), constrained_layout=True)
    fig.suptitle(title, fontfamily="Microsoft YaHei", fontsize=15)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i >= len(images):
            continue
        true = labels[i].item()
        text, color = NAMES[true], "#153950"
        if testing:
            pred = predictions[i].item()
            color = "#06734e" if pred == true else "#c73735"
            text = f"预测 {NAMES[pred]}\n真实 {NAMES[true]}"
        ax.imshow(images[i, 0] * 0.5 + 0.5, cmap="gray", vmin=0, vmax=1,
                  interpolation="nearest")
        ax.set_title(text, color=color, fontfamily="Microsoft YaHei", fontsize=10)
    RESULTS.mkdir(exist_ok=True)
    file = "predictions.png" if testing else "train_samples.png"
    fig.savefig(RESULTS / file, dpi=130)
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    torch.manual_seed(17)
    train_loader = make_loader("train", batch_size=32)
    b_x, b_y = next(iter(train_loader))
    print("输入形状", b_x.shape, "标签形状", b_y.shape)
    print("前 20 张的标签", b_y[:20].tolist())
    show_images(b_x[:20], b_y[:20])
