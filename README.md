基于深度学习的 PCB 工业缺陷检测系统 (PCB Defect Detection System)

📖 项目简介 (Introduction)

本项目是一个面向工业场景的印刷电路板（PCB）外观缺陷自动化检测系统。针对 PCB 缺陷微小、样本稀缺及工业现场对实时性要求高的痛点，系统设计了双模型对标架构：

高精度分支 (Faster R-CNN)：引入 DINO 自监督预训练 权重进行迁移学习，并优化了 Anchor 策略，专门用于微小缺陷（如铜刺、断路）的精细化检测。

高速度分支 (YOLOv8)：采用端到端架构，用于满足工业流水线的实时检测需求。

系统包含完整的 PySide6 工业级 GUI 界面，支持实时视频流监控、单图核验、批量处理及缺陷日志追溯。

🛠️ 核心功能 (Key Features)

多模型支持：无缝切换 Faster R-CNN (ResNet50+FPN) 与 YOLOv8s。

自监督增强：集成 DINO (Self-Distillation with no labels) 预训练策略，显著提升小样本下的特征提取能力。

小目标优化：针对 PCB 细微缺陷优化的 Anchor 尺寸（Min Size: 8px）及目标中心裁剪机制。

可解释性分析：集成 Grad-CAM 热力图可视化，直观展示模型关注区域。

工业级交互：

实时缺陷红框报警。

检测结果自动存图与 CSV 日志记录。

支持摄像头采集与本地文件批量扫描。

📂 数据集 (Dataset)

数据集包含 6 类典型 PCB 缺陷（基于 LabelMe 标注并转换为 COCO/YOLO 格式）：

|

| ID | 缺陷名称 (En) | 中文名称 | 特征描述 || 1 | missing_hole | 缺失孔 | 应该有孔的地方未打孔 || 2 | mouse_bite | 鼠咬 | 边缘出现缺口 || 3 | open_circuit | 开路/断路 | 导线断裂，不连通 || 4 | short | 短路 | 两条导线异常连接 || 5 | spur | 杂散/铜刺 | 导线边缘多出的细小铜刺 || 6 | spurious_copper | 伪铜 | 基板上多余的铜块 |

🚀 快速开始 (Quick Start)

1. 环境配置

请确保安装了 NVIDIA 显卡驱动及 CUDA 环境。

pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu118](https://download.pytorch.org/whl/cu118)pip install ultralytics pyside6 opencv-python pandas matplotlib tqdm pycocotools

2. 目录结构

确保你的数据放置在 data/ 目录下：

PCB_Inspection_System/├── data/│ ├── images/ # 原始图片│ └── jsons/ # LabelMe 标注文件├── weights/ # 存放权重文件├── runs/ # 训练日志与结果├── main.py # [入口] 系统启动脚本└── ...

3. 运行系统

本项目提供统一的入口脚本 main.py。

启动 GUI 图形界面（默认）：

python main.py

使用 YOLOv8 进行命令行推理：

python main.py --mode cli --model yolo --source data/test_images

使用 Faster R-CNN 进行命令行推理：

python main.py --mode cli --model faster_rcnn --source data/test_images

📊 性能表现 (Performance)

在 NVIDIA RTX 3050 (4GB) 硬件环境下测试：

| 模型架构 | mAP@0.5 | 推理速度 (FPS) | 适用场景 || Faster R-CNN (DINO SSL) | ~79.0% | ~15 FPS | 离线精检、微小缺陷分析 || YOLOv8s | ~92.5% | ~65 FPS | 在线实时监控、初筛 |

注：Faster R-CNN 虽然 FPS 较低，但在"鼠咬"和"铜刺"等极微小目标的召回率上具有显著优势。

📜 引用与致谢

Ultralytics YOLOv8

DINO: Emerging Properties in Self-Supervised Vision Transformers
