from pathlib import Path

from PIL import ImageOps
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader


# AI补充：所有路径以脚本所在文件夹为准，在 VS Code 里直接点运行也能找到图片。
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
WEIGHTS = RESULTS / "best_model.pth"
NAMES = ["避雷器", "断路器", "变压器"]
CLASS_TO_IDX = {"arrester": 0, "breaker": 1, "transformer": 2}


def resize_image(img):
    # AI补充：按原比例缩放，空白部分补灰边，避免把细长的避雷器拉宽。
    return ImageOps.pad(img, (28, 28), color=128)


transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Lambda(resize_image),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


def make_loader(split, batch_size=32):
    # AI补充：直接读已分好的 train、val、test，不再使用 random_split。
    dataset = ImageFolder(DATA / split, transform=transform)
    if dataset.class_to_idx != CLASS_TO_IDX:
        raise ValueError(f"{split} 的类别文件夹不匹配，实际为 {dataset.class_to_idx}")
    return DataLoader(dataset, batch_size=batch_size, shuffle=(split == "train"),
                      num_workers=0)


if __name__ == "__main__":
    for split in ("train", "val", "test"):
        loader = make_loader(split)
        print(split, len(loader.dataset), "张图片", len(loader), "批")
        b_x, b_y = next(iter(loader))
        print("第一批", b_x.shape, b_y.shape, NAMES[b_y[0].item()])
