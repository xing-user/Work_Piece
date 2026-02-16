import sys
import os
import argparse
import torch
from PySide6.QtWidgets import QApplication

# --- 导入你的子模块 ---
try:
    from pcb_inspection_system_v2 import PCBInspectorFinal
    # 尝试导入推理模块，用于 CLI 模式
    import inference
except ImportError as e:
    print(f"❌ 模块导入失败: {e}")
    print("请确保 'pcb_inspection_system_v2.py' 和 'inference.py' 在同一目录下。")
    sys.exit(1)

# --- 全局配置 (请根据实际路径修改) ---
# 确保这些路径指向你真实存在的权重文件
DEFAULT_YOLO_WEIGHTS = r"runs/pcb/pcb_defect_exp/weights/best.pt"
DEFAULT_FCNN_WEIGHTS = r"runs/train/pcb_cnn/best.pth"


def launch_gui():
    """启动 PySide6 图形化界面"""
    print("🚀 正在启动 PCB 工业检测系统 GUI...")
    app = QApplication(sys.argv)

    # 设置全局字体
    from PySide6.QtGui import QFont
    font = QFont("Microsoft YaHei", 9)
    app.setFont(font)

    # 检查权重是否存在，给个温馨提示（不强行退出，方便调试界面）
    if not os.path.exists(DEFAULT_YOLO_WEIGHTS):
        print(f"⚠️ 警告: 未找到默认 YOLO 权重: {DEFAULT_YOLO_WEIGHTS}")
    if not os.path.exists(DEFAULT_FCNN_WEIGHTS):
        print(f"⚠️ 警告: 未找到默认 Faster R-CNN 权重: {DEFAULT_FCNN_WEIGHTS}")

    try:
        # 修复点：这里必须传入两个路径参数
        window = PCBInspectorFinal(
            yolo_path=DEFAULT_YOLO_WEIGHTS,
            fcnn_path=DEFAULT_FCNN_WEIGHTS
        )
        window.show()
        sys.exit(app.exec())
    except Exception as e:
        print(f"❌ GUI 启动发生错误: {e}")
        # 打印详细堆栈以便调试
        import traceback
        traceback.print_exc()
        sys.exit(1)


def run_cli(args):
    """运行命令行推理模式"""
    print("=" * 40)
    print(f"🔧 命令行推理模式启动")
    print(f"🎯 模型架构: {args.model}")
    print(f"📂 数据来源: {args.source}")
    print("=" * 40)

    # 动态修改 inference.py 中的全局变量配置
    inference.MODEL_TYPE = args.model
    inference.IMAGE_DIR = args.source
    inference.SAVE_DIR = args.output
    inference.CONF_THRESHOLD = args.conf

    # 设置权重路径
    if args.weights:
        inference.MODEL_PATH = args.weights
    else:
        if args.model == 'yolov8':
            inference.MODEL_PATH = DEFAULT_YOLO_WEIGHTS
        else:
            inference.MODEL_PATH = DEFAULT_FCNN_WEIGHTS

    if not os.path.exists(inference.MODEL_PATH):
        print(f"❌ 错误: 找不到权重文件 {inference.MODEL_PATH}")
        print("请检查路径或先运行训练脚本。")
        return

    # 调用 inference.py 的主逻辑
    inference.run_inference()


def main():
    parser = argparse.ArgumentParser(description="PCB 缺陷检测系统统一入口")

    parser.add_argument('--mode', type=str, default='gui', choices=['gui', 'cli'],
                        help='运行模式: "gui" (图形界面) 或 "cli" (命令行批量推理)')

    # 以下参数仅在 --mode cli 时生效
    parser.add_argument('--model', type=str, default='yolov8', choices=['yolov8', 'faster_rcnn'],
                        help='[CLI专用] 选择使用的模型架构')
    parser.add_argument('--source', type=str, default='data/test_images',
                        help='[CLI专用] 待检测图片文件夹路径')
    parser.add_argument('--weights', type=str, default=None,
                        help='[CLI专用] 权重文件路径 (默认自动寻找最佳权重)')
    parser.add_argument('--output', type=str, default='inference_results',
                        help='[CLI专用] 结果保存路径')
    parser.add_argument('--conf', type=float, default=0.5,
                        help='[CLI专用] 置信度阈值')

    args = parser.parse_args()

    if args.mode == 'gui':
        launch_gui()
    else:
        run_cli(args)


if __name__ == "__main__":
    main()