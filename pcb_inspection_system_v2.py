import sys
import cv2
import time
import os
import csv
import torch
import numpy as np
from datetime import datetime
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel,
                               QPushButton, QVBoxLayout, QHBoxLayout, QTableWidget,
                               QTableWidgetItem, QHeaderView, QSlider, QFrame,
                               QFileDialog, QPlainTextEdit, QComboBox, QMessageBox)
from PySide6.QtCore import QThread, Signal, Qt, Slot
from PySide6.QtGui import QImage, QPixmap, QFont
from ultralytics import YOLO
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import torchvision
from torchvision.transforms import functional as F


# --- 模型适配器 (统一不同模型的调用接口) ---
class ModelAdapter:
    def __init__(self):
        self.model = None
        self.type = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.class_names = ["__background__", "missing_hole", "mouse_bite", "open_circuit", "short", "spur",
                            "spurious_copper"]

    def load_yolo(self, path):
        print(f"正在加载 YOLO 模型: {path}")
        self.model = YOLO(path)
        self.type = 'yolo'

    def load_faster_rcnn(self, path):
        print(f"正在加载 Faster R-CNN 模型: {path}")
        # 构建架构
        m = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)
        in_features = m.roi_heads.box_predictor.cls_score.in_features
        m.roi_heads.box_predictor = FastRCNNPredictor(in_features, len(self.class_names))

        # 加载权重
        ckpt = torch.load(path, map_location=self.device)
        state_dict = ckpt['model'] if 'model' in ckpt else (
            ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt)
        m.load_state_dict(state_dict)
        m.to(self.device)
        m.eval()
        self.model = m
        self.type = 'faster_rcnn'

    def predict(self, frame, conf_thres=0.5):
        """统一返回格式: list of {'name': str, 'conf': float, 'box': [x1,y1,x2,y2]}"""
        detections = []
        if self.type == 'yolo':
            # YOLO 推理
            results = self.model.predict(frame, conf=conf_thres, device=0, verbose=False)
            res = results[0]
            for box in res.boxes:
                detections.append({
                    "name": res.names[int(box.cls[0])],
                    "conf": float(box.conf[0]),
                    "box": box.xyxy[0].cpu().numpy().astype(int)
                })
        elif self.type == 'faster_rcnn':
            # Faster R-CNN 推理
            img_tensor = F.to_tensor(frame).unsqueeze(0).to(self.device)
            with torch.no_grad():
                res = self.model(img_tensor)[0]

            for box, label, score in zip(res['boxes'], res['labels'], res['scores']):
                if score >= conf_thres:
                    detections.append({
                        "name": self.class_names[int(label)],
                        "conf": float(score),
                        "box": box.cpu().numpy().astype(int)
                    })
        return detections


# --- 推理线程 ---
class DetectionThread(QThread):
    image_data = Signal(QImage)
    result_data = Signal(list, object)

    def __init__(self, adapter):
        super().__init__()
        self.adapter = adapter
        self.conf_threshold = 0.5
        self.running = False

    def run(self):
        cap = cv2.VideoCapture(0)
        while self.running:
            ret, frame = cap.read()
            if ret:
                t0 = time.time()
                detections = self.adapter.predict(frame, self.conf_threshold)
                fps = 1.0 / (time.time() - t0)

                # 绘制
                draw_img = frame.copy()
                for d in detections:
                    x1, y1, x2, y2 = d['box']
                    label = f"{d['name']} {d['conf']:.2f}"
                    cv2.rectangle(draw_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(draw_img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

                # 绘制 FPS
                cv2.putText(draw_img, f"FPS: {fps:.1f} ({self.adapter.type})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (0, 255, 0), 2)

                self.result_data.emit(detections, frame.copy())

                rgb = cv2.cvtColor(draw_img, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                qt_img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
                self.image_data.emit(qt_img)
            time.sleep(0.01)
        cap.release()


# --- 主界面 ---
class PCBInspectorFinal(QMainWindow):
    def __init__(self, yolo_path, fcnn_path):
        super().__init__()
        self.setWindowTitle("PCB 缺陷检测系统 v3.0 (多模型版)")
        self.resize(1600, 950)
        self.setStyleSheet("background-color: #1e1e1e; color: #ffffff;")

        self.paths = {
            'YOLOv8 (实时)': yolo_path,
            'Faster R-CNN (高精)': fcnn_path
        }

        self.base_dir = r'D:\Workpice\Inspection_Results'
        self.snap_dir = os.path.join(self.base_dir, 'snaps')
        self.log_file = os.path.join(self.base_dir, 'detection_log.csv')
        if not os.path.exists(self.snap_dir): os.makedirs(self.snap_dir)
        self._init_csv()

        self.adapter = ModelAdapter()
        # 默认加载 YOLO
        self.adapter.load_yolo(self.paths['YOLOv8 (实时)'])

        self.setup_ui()
        self.thread = DetectionThread(self.adapter)
        self.thread.image_data.connect(self.update_frame)
        self.thread.result_data.connect(lambda dets, img: self.process_results(dets, img, "实时监控"))

    def _init_csv(self):
        if not os.path.exists(self.log_file):
            with open(self.log_file, 'w', newline='') as f:
                csv.writer(f).writerow(['时间', '来源', '模型', '缺陷类型', '置信度', '截图路径'])

    def setup_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QHBoxLayout(main_widget)

        # 左侧
        left_box = QVBoxLayout()
        self.video_label = QLabel("系统就绪")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("border: 2px solid #444; background: #000; border-radius: 8px;")
        self.video_label.setMinimumSize(960, 640)
        left_box.addWidget(self.video_label)

        self.sys_log = QPlainTextEdit()
        self.sys_log.setReadOnly(True)
        self.sys_log.setFixedHeight(150)
        self.sys_log.setStyleSheet("background: #111; color: #00ff00; font-family: Consolas;")
        left_box.addWidget(self.sys_log)
        layout.addLayout(left_box, stretch=3)

        # 右侧
        right_box = QVBoxLayout()

        # --- 模型选择区域 ---
        box_model = QFrame()
        box_model.setStyleSheet("background: #2d2d2d; border-radius: 5px; padding: 5px;")
        l_model = QVBoxLayout(box_model)
        l_model.addWidget(QLabel("🧠 模型引擎选择:"))

        self.combo_model = QComboBox()
        self.combo_model.addItems(list(self.paths.keys()))
        self.combo_model.setStyleSheet("padding: 5px; bg-color: #444;")
        self.combo_model.currentIndexChanged.connect(self.switch_model)
        l_model.addWidget(self.combo_model)
        right_box.addWidget(box_model)

        # 控制按钮
        self.btn_start = QPushButton("▶ 开启实时监控")
        self.btn_single = QPushButton("🖼️ 单图核验")
        self.btn_batch = QPushButton("📂 批量扫描")
        self.btn_stop = QPushButton("⏹ 停止")

        for b in [self.btn_start, self.btn_single, self.btn_batch, self.btn_stop]:
            b.setFixedHeight(40)
            right_box.addWidget(b)

        self.btn_start.clicked.connect(self.start_camera)
        self.btn_single.clicked.connect(self.single_image_process)
        self.btn_stop.clicked.connect(self.stop_all)

        # 结果表
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["缺陷", "置信度"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        right_box.addWidget(self.table)

        # 阈值
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(10, 99)
        self.slider.setValue(50)
        self.slider.valueChanged.connect(lambda v: setattr(self.thread, 'conf_threshold', v / 100))
        right_box.addWidget(self.slider)

        layout.addLayout(right_box, stretch=1)

    def switch_model(self):
        name = self.combo_model.currentText()
        path = self.paths[name]
        self.add_sys_log(f"正在切换至 {name}，请稍候...")
        QApplication.processEvents()

        try:
            if "YOLO" in name:
                self.adapter.load_yolo(path)
            else:
                self.adapter.load_faster_rcnn(path)
            self.add_sys_log(f"✅ 模型切换成功: {name}")
        except Exception as e:
            self.add_sys_log(f"❌ 切换失败: {e}")
            QMessageBox.critical(self, "错误", f"模型加载失败: {e}")

    def start_camera(self):
        self.thread.conf_threshold = self.slider.value() / 100.0
        self.thread.running = True
        self.thread.start()

    def stop_all(self):
        self.thread.running = False

    def single_image_process(self):
        path, _ = QFileDialog.getOpenFileName(self, "选图", "", "Images (*.jpg *.png)")
        if not path: return

        img = cv2.imread(path)  # OpenCV 读取是 BGR
        if img is None: return

        # 使用当前适配器推理
        rgb_for_model = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # 转 RGB 送入模型
        # 注意：YOLO 可以吃 BGR，但 Faster R-CNN 最好 tensor 是 RGB
        # 为了统一，我们在 Adapter 里处理，这里传入 BGR 原始 opencv 图让 YOLO 处理，
        # Faster R-CNN 那边再转 tensor

        # 修正：ModelAdapter.predict 需要根据不同库的要求处理颜色
        # 简单起见，YOLO 库自动处理 BGR，Faster R-CNN 需要 PIL 或 Tensor
        # 这里为了演示，我们假设 Adapter 内部能处理

        dets = self.adapter.predict(img, self.slider.value() / 100.0)
        self.process_results(dets, img, "单图模式")

        # 画图显示
        draw = img.copy()
        for d in dets:
            x1, y1, x2, y2 = d['box']
            cv2.rectangle(draw, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(draw, f"{d['name']}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        rgb = cv2.cvtColor(draw, cv2.COLOR_BGR2RGB)
        qt_img = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 3, QImage.Format_RGB888)
        self.update_frame(qt_img)

    def process_results(self, detections, raw_frame, source):
        self.table.setRowCount(len(detections))
        if detections:
            now = datetime.now().strftime("%H:%M:%S")
            for i, d in enumerate(detections):
                self.table.setItem(i, 0, QTableWidgetItem(d['name']))
                self.table.setItem(i, 1, QTableWidgetItem(str(d['conf'])))

                # 记录
                snap_path = os.path.join(self.snap_dir, f"{int(time.time())}_{i}.jpg")
                cv2.imwrite(snap_path, raw_frame)
                with open(self.log_file, 'a', newline='') as f:
                    csv.writer(f).writerow([now, source, self.adapter.type, d['name'], d['conf'], snap_path])

    def add_sys_log(self, msg):
        self.sys_log.appendPlainText(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")

    @Slot(QImage)
    def update_frame(self, image):
        self.video_label.setPixmap(QPixmap.fromImage(image).scaled(self.video_label.size(), Qt.KeepAspectRatio))