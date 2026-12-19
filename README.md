# LeNet 复现与电力设备分类

[![在 Google Colab 中运行](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chengchengkkk/LeNet/blob/main/run_on_colab.ipynb)

用 PyTorch 复现 LeNet，并把服饰十分类改为电力设备三分类。两个实验各有一套训练脚本、测试脚本和已训练权重。第一次运行建议先测试电力设备模型，查看识别结果。

| 实验 | 目录 | 训练 / 验证 / 测试 | 仓库权重的测试准确率 |
| --- | --- | ---: | ---: |
| 避雷器、断路器、变压器 | [lenetfuxian](lenetfuxian/) | 1,219 / 306 / 255 | **72.94%**（186 / 255） |
| FashionMNIST 服饰十分类 | 根目录 | 48,000 / 12,000 / 10,000 | **87.18%**（8,718 / 10,000） |

## 在 Colab 中运行

1. 点上方的 **Open in Colab**。登录 Google 账号后，选择 **运行时 → 全部运行**。部分中文界面将运行时称为“代码执行程序”。默认设置使用 CPU 即可完成测试。
2. 看第 4 格的准确率、混淆矩阵和抽样图片。绿色表示预测正确，红色表示预测错误。准确率使用完整测试集计算。
3. 需要下载结果时，勾选第 5 格的 `SAVE_NOW`，单独再运行这一格。压缩包内包含权重和预测图。电力实验还包含混淆矩阵及逐张预测记录。
4. 想自己训练时，在第 1 格勾选 `TRAIN`，先把 `EPOCHS` 设为 1，再全部运行。正式实验可设为 20。选用 GPU 时先在“更改运行时类型”里切换，再从头运行。
5. 想测试服饰模型时，选 `TASK = "fashion"` 并关闭 `TRAIN`。运行时会自动下载 FashionMNIST。

每次执行第 2 格都会创建新的临时目录并下载仓库当前版本。重要结果请在断开运行时之前下载。[查看笔记本](run_on_colab.ipynb) · [Colab 运行环境说明](https://research.google.com/colaboratory/faq.html)

## 电力设备实验

上排是彩色裁剪图，下排是保持比例、补边并转换后的 28×28 单通道输入。最后一层输出三个类别分数。

![设备原图与网络输入](lenetfuxian/results/input_comparison.png)

网络使用两组卷积、Sigmoid 与平均池化，再接三层全连接层。训练使用 Adam、学习率 0.001、交叉熵损失和 32 张一批。随仓库发布的电力设备模型训练了 20 轮，第 18 轮的验证准确率最高，为 77.45%。

| 真实类别 ＼ 预测类别 | 避雷器 | 断路器 | 变压器 |
| --- | ---: | ---: | ---: |
| 避雷器 | **86** | 18 | 8 |
| 断路器 | 32 | **68** | 1 |
| 变压器 | 7 | 3 | **32** |

最常见的错误是把断路器识别成避雷器，101 张断路器中有 32 张出现这一错误。可在[逐图预测表](lenetfuxian/results/test_predictions.csv)中找到对应文件。

[训练曲线](lenetfuxian/results/curves.png) · [预测示例](lenetfuxian/results/predictions.png) · [电力实验说明](lenetfuxian/README.md)

## 在本地运行

在项目根目录打开终端。已有兼容的 PyTorch 环境时可以沿用。建议使用虚拟环境。

```bash
python -m pip install -r requirements.txt
python lenetfuxian/model_test.py
python lenetfuxian/predict.py
```

| 任务 | 电力设备 | FashionMNIST |
| --- | --- | --- |
| 看数据样例 | `python lenetfuxian/plot.py` | `python plot.py` |
| 看模型结构 | `python lenetfuxian/model.py` | `python model.py` |
| 测试已有权重 | `python lenetfuxian/model_test.py` | `python model_test.py` |
| 从头训练 | `python lenetfuxian/model_train.py --epochs 20` | `python model_train.py --epochs 20` |

本地重新训练会更新对应的权重和曲线。需要保留已有结果时先备份，再运行训练和测试。电力模型的权重位于 `lenetfuxian/results/best_model.pth`，服饰模型的权重位于根目录 `best_model.pth`。两者输出类别数不同，无法互换。硬件、依赖版本和随机划分都可能影响重新训练的结果。

## 数据与适用范围

- 电力图片来自 Andreas Gomes 发布的 [变电站 15 类设备数据集](https://zenodo.org/records/7884270)，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。按照原标注裁剪、缩放、筛选和分组后，保留 586 张原图中的 1,780 张可见光设备图。[索引表](lenetfuxian/data/index.csv)记录了原始文件、裁剪框和分组。
- 同一原图的裁剪样本保留在同一个集合。照片来自同一座变电站，缺少可靠的设备实体编号。跨站点、跨设备识别能力仍需独立验证。当前实验只对单个设备的近景进行分类，没有红外配对数据。
- [FashionMNIST](https://github.com/zalandoresearch/fashion-mnist) 由 Zalando Research 提供。首次运行下载到本机的 `data/`，该目录由 Git 忽略。
