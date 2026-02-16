import os
from ultralytics import YOLO
import pandas as pd
import matplotlib.pyplot as plt


def train_pcb_yolo():
    # 1. 加载预训练模型
    # 3050 4GB 建议使用 yolov8s.pt (轻量且精度不错)
    model = YOLO('yolov8s.pt')

    # 2. 开始训练
    # 这里的 project 和 name 决定了你的文件存放在哪里
    project_path = 'runs/pcb'
    exp_name = 'pcb_defect_exp'

    model.train(
        data='pcb.yaml',  # 确保你的 pcb.yaml 路径正确
        epochs=30,  # 建议与 Faster R-CNN 轮数保持一致以便对比曲线
        imgsz=800,  # 4GB显存建议保持在800
        batch=8,  # 3050建议从8开始，若 OOM 则改为 4
        device=0,  # 使用 GPU 0
        workers=0,  # 解决 Windows 线程报错
        amp=True,  # 混合精度训练，节省显存
        project=project_path,
        name=exp_name,
        exist_ok=True  # 覆盖同名实验，方便反复调试
    )

    # 3. 训练完成后，自动打印数据位置并尝试生成对比图
    results_csv = os.path.join(project_path, exp_name, 'results.csv')

    if os.path.exists(results_csv):
        print(f"\n✅ 训练成功！指标数据位于: {results_csv}")
        generate_custom_plots(results_csv, os.path.join(project_path, exp_name))
    else:
        print("\n❌ 未找到 results.csv，请检查训练是否正常完成。")


def generate_custom_plots(csv_path, save_dir):
    """
    读取 YOLO 的 results.csv 并生成一个风格统一的图表
    方便与 Faster R-CNN 的结果进行直观对比
    """
    try:
        df = pd.read_csv(csv_path)
        # 去除列名的空格
        df.columns = [c.strip() for c in df.columns]

        fig, ax = plt.subplots(1, 2, figsize=(12, 5))

        # 提取 Loss (YOLO有多种Loss，这里取总和或主Loss)
        # YOLOv8 CSV 列名通常包含 train/box_loss, train/cls_loss 等
        train_loss = df['train/box_loss'] + df['train/cls_loss'] + df['train/dfl_loss']

        ax[0].plot(df['epoch'], train_loss, label='YOLOv8 Total Loss', color='blue')
        ax[0].set_title('YOLOv8 Training Loss')
        ax[0].set_xlabel('Epoch')
        ax[0].set_ylabel('Loss')
        ax[0].legend()
        ax[0].grid(True, alpha=0.3)

        # 提取 mAP
        ax[1].plot(df['epoch'], df['metrics/mAP50(B)'], label='mAP@0.5', color='green')
        ax[1].plot(df['epoch'], df['metrics/mAP50-95(B)'], label='mAP@0.5:0.95', color='orange')
        ax[1].set_title('YOLOv8 Validation mAP')
        ax[1].set_xlabel('Epoch')
        ax[1].set_ylabel('mAP')
        ax[1].legend()
        ax[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'custom_comparison_plot.png'))
        print(f"📈 已生成自定义对比图: {os.path.join(save_dir, 'custom_comparison_plot.png')}")
    except Exception as e:
        print(f"⚠️ 自动绘图失败（可能是列名不匹配）: {e}")


if __name__ == '__main__':
    train_pcb_yolo()