import argparse
from pathlib import Path

import torch
from PIL import Image, ImageOps

from data_loader import DATA, NAMES, transform
from model_test import load_model


def predict(path):
    # AI补充：输入一张只包含主要设备的近景图，沿用训练时的预处理。
    with Image.open(path) as img:
        image = ImageOps.exif_transpose(img).convert("RGB")
        b_x = transform(image).unsqueeze(0)
    model = load_model("cpu")
    with torch.no_grad():
        scores = model(b_x)
        probs = torch.softmax(scores, dim=1)[0]
    print("输入文件", path)
    print("预测类别", NAMES[probs.argmax().item()])
    for name, prob in zip(NAMES, probs.tolist()):
        print(f"{name}  {prob:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LeNet 单张设备图片分类")
    parser.add_argument("image", nargs="?", type=Path, help="一张设备照片的路径")
    args = parser.parse_args()
    path = args.image
    if path is None:
        path = sorted((DATA / "test" / "transformer").glob("*.jpg"))[0]
        print("未提供照片，使用测试集中的第一张变压器图片演示。")
    predict(path)
