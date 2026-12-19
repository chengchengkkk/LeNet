# 用 LeNet 识别避雷器、断路器和变压器

可在 [Google Colab](https://colab.research.google.com/github/chengchengkkk/LeNet/blob/main/run_on_colab.ipynb) 中运行，也可在 VS Code 中打开本目录，选择已安装项目依赖的 Python 环境。已经有训练好的权重，直接运行 model_test.py 就能看到结果。所有数据和结果路径都相对于本项目目录。

## 运行顺序

| 想做的事 | 直接运行 | 屏幕或文件输出 |
| --- | --- | --- |
| 核对数据 | data_loader.py | 显示三个集合的数量和第一批的形状 |
| 看送进网络的图片 | plot.py | results/train_samples.png |
| 看模型结构 | model.py | 最后一层输出 3 个分数，共 61,111 个可训练参数 |
| 重新训练 | model_train.py | results/best_model.pth、history.csv 和 curves.png |
| 测试最佳模型 | model_test.py | 显示全量准确率，保存 predictions.png、confusion.csv 和 test_predictions.csv |
| 预测一张图 | predict.py | 打印预测类别和三个类别的概率 |

再次训练会更新本目录 results 中的权重、历史和曲线。训练完请再运行一次 model_test.py，让测试表格与新权重对应。外层 LeNet 的权重与这套代码相互独立。

## 自己从原版改一遍

1. 在原版 model.py 的初始化函数里，将最后一层 `nn.Linear(84, 10)` 改成 `nn.Linear(84, 3)`。保留原来的卷积、Sigmoid、平均池化、全连接层和 forward 顺序。
2. 对照 data_loader.py，将原来的 FashionMNIST 换成 `ImageFolder(DATA / split, transform=transform)`。分别传入 train、val、test。原数据已经分组，每次训练都使用相同划分，省去 random_split。
3. 读图时转单通道，按比例缩放并补边至 28×28，转张量，再用均值 0.5、标准差 0.5 归一化。磁盘上的彩色图保持原样。
4. 在 model_train.py 里，训练和验证分别调用 `make_loader("train")` 与 `make_loader("val")`。每个完整批次有 32 张图，输出形状为 [32, 3]。训练集最后一批只有 3 张，统计损失时乘以实际批量。继续使用原版 Adam、0.001 学习率和交叉熵，验证阶段用 eval 和 no_grad。
5. 在 model_test.py 中加载本项目的最佳权重，调用 `make_loader("test")`。编号 0、1、2 依次对应 arrester（避雷器）、breaker（断路器）、transformer（变压器）。混淆矩阵每一行都是真实类别，每一列都是预测类别。

## 本次实验

训练 1,219 张，验证 306 张，测试 255 张。随机种子 17，训练 20 轮，按验证准确率选择第 18 轮（77.45%）。用选中的权重测试，答对 186 张，准确率 72.94%。其中 101 张断路器有 32 张被判为避雷器。预测图固定抽取 20 张用于查看，准确率按全部 255 张计算。重跑结果可能因硬件或运算差异略有变化。

## 用自己的照片

在本目录打开 PowerShell，把下面的示例路径换成自己的设备近景图片路径。

```powershell
python .\predict.py 'D:\照片\设备.jpg'
```

不传路径时示范一张已有测试图片。模型只会在这三个类别中选择一个。请先把一张全景中的目标设备单独裁出，其他设备类别也会被强制分到这三类之一。

## 数据来源

data 是 PowerDataset/rgb 中 train、val、test 的独立副本。data/index.csv 记录裁剪位置、来源和分组。原始数据由 Andreas Gomes 发布于 [Zenodo 7884270](https://zenodo.org/records/7884270)，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。此处使用经过裁剪、筛选、缩放与分组的可见光设备图。照片来自同一变电站，缺少设备实体编号，跨站点或全新设备的识别能力仍待验证。
