
使用Python语言 + 深度学习框架YOLOv8模型训练地铁安检数据集 通过训练的地铁铁路X光射线安检检测数据集的权重，推理识别刀枪锤子打火机充电宝等
@[toc]
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/75e1eb2319da4f7bba4cc65e0af066d4.png)

**数据集描述：**
地铁铁路X光安检检测数据集12类， 
地铁铁路X光安检检测数据集的表格：

| 类别       | 英文名称   | 训练集图片数 | 验证集图片数 | 测试集图片数 |
|------------|------------|---------------|---------------|---------------|
| 警棍       | Baton      | -             | -             | -             |
| 子弹       | Bullet     | -             | -             | -             |
| 枪         | Gun        | -             | -             | -             |
| 刀         | Knife      | -             | -             | -             |
| 锤子       | Hammer     | -             | -             | -             |
| 手铐       | HandCuffs  | -             | -             | -             |
| 打火机     | Lighter    | -             | -             | -             |
| 喷雾器     | Sprayer    | -             | -             | -             |
| 钳子       | Pliers     | -             | -             | -             |
| 充电宝     | Powerbank  | -             | -             | -             |
| 剪刀       | Scissors   | -             | -             | -             |
| 扳手       | Wrench     | -             | -             | -             |
| **总计**   |            | **7838**      | **980**       | **980**       |

由9798张图片组成，并按8:1:1的比例分配为训练集（7838张）、验证集（980张）和测试集（980张）。 若要获取每个类别的详细分布情况，需要进一步的数据集说明或分析。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1dae56a3e14541e690a9121cf2101eda.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c5e79c1d3d934824a55378287b092039.png)
 **X-ray安检YOLO数据集（12分类）** 的 **完整、详细、适合初学者的训练、推理、评估及模型调用代码**，使用 **YOLOv8** 实现。

---

## ✅ 一、环境准备（Python + YOLOv8）

### 1. 安装 Anaconda（可选但推荐）
下载地址：https://www.anaconda.com/products/distribution

### 2. 创建虚拟环境并安装依赖

```bash
# 创建虚拟环境
conda create -n xray_detection python=3.8
conda activate xray_detection

# 安装 PyTorch（根据 CUDA 版本选择）
# 例如：CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装 YOLOv8（Ultralytics）
pip install ultralytics opencv-python numpy matplotlib tqdm
```

> 📌 验证安装成功：
> ```python
> import torch
> print(torch.cuda.is_available())  # 应输出 True（如果有GPU）
> ```

---

## 📁 二、数据集结构

确保数据集按如下结构组织：

```
xray_dataset/
├── images/
│   ├── train/      # 7838 张
│   ├── val/        # 980 张
│   └── test/       # 980 张
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```

### `data.yaml` 文件内容

```yaml
train: ./xray_dataset/images/train
val: ./xray_dataset/images/val
test: ./xray_dataset/images/test

nc: 12
names: 
  - Baton
  - Bullet
  - Gun
  - Knife
  - Hammer
  - HandCuffs
  - Lighter
  - Sprayer
  - Pliers
  - Powerbank
  - Scissors
  - Wrench
```

---

## 🚀 三、训练模型（train.py）

```python
# train.py
from ultralytics import YOLO
import torch

def train_model():
    # 检查 GPU
    device = 0 if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # 加载预训练模型（推荐使用 yolov8n / yolov8s）
    model = YOLO('yolov8n.pt')  # 也可以用 yolov8s.pt 获取更高精度

    # 开始训练
    results = model.train(
        data='xray_dataset/data.yaml',     # 数据配置文件路径
        epochs=100,                        # 训练轮数
        imgsz=640,                         # 输入图像大小（可调整）
        batch=16,                          # 批次大小（根据显存调整）
        name='xray_train',                 # 实验名称
        project='runs/detect',             # 保存路径
        save=True,                         # 保存模型
        save_period=10,                    # 每10轮保存一次
        device=device,                     # 使用 GPU
        workers=4,                         # 数据加载线程数
        patience=20,                       # 早停：20轮无提升则停止
        optimizer='AdamW',                 # 优化器（可选 SGD, AdamW）
        lr0=0.01,                          # 初始学习率
        augment=True                       # 启用数据增强（旋转、翻转等）
    )

    print("训练完成！")
    return results

if __name__ == '__main__':
    train_model()
```

> ✅ 训练结束后，模型权重将保存在：
> ```
> runs/detect/xray_train/weights/best.pt   # 最佳模型
> runs/detect/xray_train/weights/last.pt   # 最后一轮模型
> ```

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f8d0bc07f952415abc4b67fd1f740c3f.png)

## 🔍 四、推理检测（detect.py）

```python
# detect.py
from ultralytics import YOLO
import cv2

def detect_image(image_path, output_path='output.jpg'):
    # 加载训练好的模型
    model = YOLO('runs/detect/xray_train/weights/best.pt')

    # 进行预测
    results = model.predict(
        source=image_path,
        save=True,                    # 保存带框的图像
        project='runs/detect/predict', # 保存路径
        name='result',
        conf=0.5,                     # 置信度阈值
        show=False                    # 是否显示窗口
    )

    # 可选：手动绘制并保存
    for r in results:
        im_array = r.plot()  # 绘制边界框和标签
        im = r.orig_img if hasattr(r, 'orig_img') else im_array
        cv2.imwrite(output_path, im)

    print(f"检测完成，结果保存在 {output_path}")
    return output_path

if __name__ == '__main__':
    detect_image('test_image.jpg')
```

---

## 📊 五、模型评估（evaluate.py）

```python
# evaluate.py
from ultralytics import YOLO

def evaluate_model():
    # 加载训练好的模型
    model = YOLO('runs/detect/xray_train/weights/best.pt')

    # 在验证集上评估
    metrics = model.val(
        data='xray_dataset/data.yaml',
        split='val',           # 可选 'val' 或 'test'
        batch=16,
        imgsz=640,
        device=0 if torch.cuda.is_available() else 'cpu'
    )

    # 打印关键指标
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.p:.4f}")
    print(f"Recall: {metrics.box.r:.4f}")

    # 打印各类别 AP
    for i, name in enumerate(metrics.names):
        print(f"{name}: AP@0.5 = {metrics.box.ap[i]:.4f}")

if __name__ == '__main__':
    evaluate_model()
```

---

## 🧠 六、如何调用训练好的模型（封装函数）

```python
# model_utils.py
from ultralytics import YOLO

class XRayDetector:
    def __init__(self, model_path='runs/detect/xray_train/weights/best.pt'):
        self.model = YOLO(model_path)
    
    def predict(self, image_path, conf=0.5):
        results = self.model.predict(source=image_path, conf=conf)
        detections = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls)
                conf_score = float(box.conf)
                label = self.model.names[cls_id]
                detections.append({
                    'class': label,
                    'confidence': conf_score,
                    'bbox': box.xyxy[0].cpu().numpy().tolist()  # [x1, y1, x2, y2]
                })
        return detections

# 使用示例
if __name__ == '__main__':
    detector = XRayDetector()
    results = detector.predict('test_image.jpg')
    for res in results:
        print(res)
```

---

## 📈 七、训练结果可视化（可选）

YOLOv8 会自动在 `runs/detect/xray_train/` 生成：

- `results.png`：训练损失、mAP 曲线
- `confusion_matrix.png`：混淆矩阵
- `PR_curve.png`：各类别 Precision-Recall 曲线

你也可以用 Pandas 查看训练日志：

```python
import pandas as pd
df = pd.read_csv('runs/detect/xray_train/results.csv')
print(df.tail())
```

---

以上文字及代码仅供参考学习使用。
