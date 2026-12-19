import csv
import random
from pathlib import Path

import torch

from data_loader import DATA, RESULTS, WEIGHTS, NAMES, make_loader
from model import LeNet
from plot import show_images


def test_data_process():
    return make_loader("test", batch_size=32)


def load_model(device):
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"未找到 {WEIGHTS}，请先运行 model_train.py")
    model = LeNet()
    model.load_state_dict(torch.load(WEIGHTS, weights_only=True, map_location="cpu"))
    return model.to(device).eval()


def test_model_process(model, test_dataloader):
    device = next(model.parameters()).device
    model.eval()
    # AI补充：混淆矩阵的行是真实类别，列是预测类别，主对角线上是预测正确的数量。
    matrix = torch.zeros((3, 3), dtype=torch.long)
    records = []
    dataset = test_dataloader.dataset
    with torch.no_grad():
        for b_x, b_y in test_dataloader:
            output = model(b_x.to(device))
            pre_lab = torch.argmax(output, dim=1).cpu()
            # AI补充：测试集保持文件顺序，便于把预测结果对应到原始文件。
            for true, pred in zip(b_y.tolist(), pre_lab.tolist()):
                matrix[true, pred] += 1
                path, label = dataset.samples[len(records)]
                assert true == label
                records.append((str(Path(path).relative_to(DATA)), NAMES[true],
                                NAMES[pred], int(pred == true)))

    correct = matrix.diag().sum().item()
    total = len(records)
    print(f"测试准确率 {correct}/{total} = {correct/total:.2%}")
    print("混淆矩阵，列顺序为", NAMES)
    for i, name in enumerate(NAMES):
        print(name, matrix[i].tolist(), f"召回率 {matrix[i,i].item()/matrix[i].sum().item():.2%}")
    with (RESULTS / "test_predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["文件", "真实类别", "预测类别", "是否正确"])
        writer.writerows(records)
    with (RESULTS / "confusion.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["真实类别 / 预测类别"] + NAMES)
        for name, row in zip(NAMES, matrix.tolist()):
            writer.writerow([name] + row)

    # AI补充：先统计全部测试图片，再固定抽 20 张展示。
    indices = random.Random(17).sample(range(total), min(20, total))
    # AI补充：预测已经完成，画图时从同一条测试记录取出彩色原图和对应的分类结果。
    paths = [DATA / records[i][0] for i in indices]
    labels = [NAMES.index(records[i][1]) for i in indices]
    predictions = [NAMES.index(records[i][2]) for i in indices]
    show_images(paths, labels, predictions)
    return correct / total


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)
    test_model_process(model, test_data_process())
