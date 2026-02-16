基于深度学习的 PCB 缺陷检测系统
==================

📖 简介 (Introduction)
--------------------

本项目提出了一个全面的自动化系统，旨在检测印刷电路板 (PCB) 上的缺陷。针对表面瑕疵微小以及高质量训练数据稀缺的挑战，本研究实施了一种**双模型架构**，以平衡精度与效率：

1. **高精度模块 (Faster R-CNN)**：该模块集成了 **DINO (自监督蒸馏)** 预训练技术，并利用了优化的锚点生成策略。它专为高保真度地检测微小缺陷（如铜刺或微裂纹）而设计。

2. **实时推理模块 (YOLOv8)**：采用端到端架构，该模块针对高速检测进行了优化，使其适用于工业装配线上的实时监控。

系统集成了专业的 **PySide6 图形用户界面 (GUI)**，支持视频流监控、单图验证、批量处理以及全面的日志管理。
🛠️ 核心功能 (Key Features)

-----------------------

* **自适应双模架构**：系统允许在 Faster R-CNN (ResNet50+FPN) 和 YOLOv8s 架构之间无缝切换，以满足不同的操作需求。

* **增强的特征提取**：通过集成 DINO 自蒸馏协议，模型实现了卓越的特征学习能力，特别是在数据集受限的情况下。

* **微小缺陷优化**：通过校准锚点尺寸（减小至 8px）和实施以目标为中心的裁剪技术，增强了对微观异常的检测能力。

* **视觉可解释性**：引入 **Grad-CAM** 热力图，提供了模型关注区域的视觉解释，增强了透明度和可信度。

* **操作功能**：
  
  * 检测到缺陷时的实时视觉警报。
  
  * 自动将结果记录并归档图像到 CSV 格式。
  
  * 兼容实时摄像头信号和本地文件目录。

📂 数据集规范 (Dataset Specifications)
---------------------------------

数据集包含六种不同类别的 PCB 缺陷，使用 LabelMe 进行标注并转换为 COCO/YOLO 标准格式：

| ID  | 标签 (En)           | 中文名称  | 描述             |
| --- | ----------------- | ----- | -------------- |
| 1   | `missing_hole`    | 缺失孔   | 缺少所需的钻孔。       |
| 2   | `mouse_bite`      | 鼠咬    | 板边缘的不规则结构缺口。   |
| 3   | `open_circuit`    | 开路/断路 | 导电路径中的不连续性。    |
| 4   | `short`           | 短路    | 两条独立路径之间的异常连接。 |
| 5   | `spur`            | 杂散/铜刺 | 沿路径边缘的微小铜突出物。  |
| 6   | `spurious_copper` | 伪铜    | 基板上残留的多余铜材料。   |

🚀 安装与使用 (Installation and Usage)
---------------------------------

### 1. 先决条件 (Prerequisites)

请确保已正确配置 NVIDIA 驱动程序和 CUDA 计算环境。通过以下命令安装必要的依赖项：
    pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu118](https://download.pytorch.org/whl/cu118)
    pip install ultralytics pyside6 opencv-python pandas matplotlib tqdm pycocotools

### 2. 目录结构 (Directory Structure)

请确认数据集在 `data/` 目录下的组织结构如下：

```textile
PCB_Inspection_System/ 
├── data/ │
 ├── images/ # 源图像目录 │
 └── jsons/ # LabelMe 标注文件 
├── weights/ # 模型权重目录 
├── runs/ # 训练日志和结果
├── main.py # 应用程序入口点 
└── ...
```





### 3. 执行 (Execution)

统一的入口脚本 `main.py` 管理系统的操作。

**启动图形用户界面 (GUI):**

```python
python main.py
```



**通过命令行界面 (CLI) 执行 YOLOv8 推理:**

```python
python main.py --mode cli --model yolo --source data/test_images
```

**通过 CLI 执行 Faster R-CNN 推理:**
    python main.py --mode cli --model faster_rcnn --source data/test_images
📊 性能评估 (Performance Evaluation)

--------------------------------

系统在 NVIDIA RTX 3050 (4GB) 硬件平台上进行了评估。结果摘要如下：

| 模型架构                        | mAP@0.5    | 推理速度 (FPS)  | 主要应用场景      |
| --------------------------- | ---------- | ----------- | ----------- |
| **Faster R-CNN (DINO SSL)** | **~87.0%** | ~15 FPS     | 精密检测；微小缺陷分析 |
| **YOLOv8s**                 | ~92.5%     | **~65 FPS** | 实时监控；快速筛选   |

_注：虽然 Faster R-CNN 的吞吐量较低，但在检测“鼠咬”和“铜刺”等微观异常方面表现出卓越的灵敏度。_
📜 引用与致谢 (References and Acknowledgements)

------------------------------------------

本项目利用并构建于以下开源框架之上：

* [Ultralytics YOLOv8](https://www.google.com/search?q=https://github.com/ultralytics/ultralytics "null")

* [DINO: Emerging Properties in Self-Supervised Vision Transformers](https://www.google.com/search?q=https://github.com/facebookresearch/dino "null")
