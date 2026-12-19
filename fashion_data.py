"""FashionMNIST 的 HTTPS 下载地址，沿用 torchvision 的文件校验。"""
from torchvision.datasets import FashionMNIST as TorchFashionMNIST


class FashionMNIST(TorchFashionMNIST):
    mirrors = [
        "https://storage.googleapis.com/tensorflow/tf-keras-datasets/",
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    ]
