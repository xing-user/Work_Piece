import sys
import cv2
import time
import os
import csv
from datetime import datetime
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel,
                               QPushButton, QVBoxLayout, QHBoxLayout, QTableWidget,
                               QTableWidgetItem, QHeaderView, QSlider, QFrame, QFileDialog, QPlainTextEdit)
from PySide6.QtCore import QThread, Signal, Qt, Slot
from PySide6.QtGui import QImage, QPixmap, QFont
from ultralytics import YOLO


# --- 1. 推理线程 (负责视频流和实时逻辑) ---
class DetectionThread(QThread):
    image_data = Signal(QImage)
    result_data = Signal(list, object)

    def __init__(self, model_path):
        super().__init__()
        self.model = YOLO(model_path)
        self.conf_threshold = 0.7  # 初始阈值设为0.7
        self.running = False

    def run(self):
        cap = cv2.VideoCapture(0)
        while self.running:
            ret, frame = cap.read()
            if ret:
                # 推理时直接应用阈值，减少不必要的计算
                results = self.model.predict(frame, conf=self.conf_threshold, device=0, verbose=False)
                res = results[0]

                # 过滤出 >= 0.7 的结果
                detections = []
                for box in res.boxes:
                    conf = float(box.conf[0])
                    if conf >= 0.7:
                        detections.append({
                            "name": res.names[int(box.cls[0])],
                            "conf": conf
                        })

                self.result_data.emit(detections, frame.copy())

                # 绘制带框画面
                annotated = res.plot()
                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                qt_img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
                self.image_data.emit(qt_img)
            time.sleep(0.01)
        cap.release()


# --- 2. 主界面 (集成批量处理、过滤与统计) ---
class PCBInspectorFinal(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PCB 缺陷检测工业级系统 v2.0")
        self.resize(1500, 950)
        self.setStyleSheet("background-color: #1e1e1e; color: #ffffff;")

        # 路径与配置 (建议根据实际情况修改)
        self.base_dir = r'D:\Workpice\Inspection_Results'
        self.snap_dir = os.path.join(self.base_dir, 'snaps')
        self.log_file = os.path.join(self.base_dir, 'detection_log.csv')

        if not os.path.exists(self.snap_dir): os.makedirs(self.snap_dir)

        # 初始化统计与日志
        self.stats = {}
        if not os.path.exists(self.log_file):
            with open(self.log_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['Time', 'Source', 'Defect_Type', 'Confidence', 'Snapshot_Path'])

        self.setup_ui()

        # 加载模型线程
        self.thread = DetectionThread(r'D:\Workpice\runs\pcb\pcb_defect_exp\weights\best.pt')
        self.thread.image_data.connect(self.update_frame)
        self.thread.result_data.connect(lambda dets, img: self.process_results(dets, img, "Live_Camera"))

    def setup_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QHBoxLayout(main_widget)

        # --- 左边部分：图像与日志 ---
        left_box = QVBoxLayout()
        self.video_label = QLabel("系统就绪，请选择检测模式")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("border: 2px solid #444; background: #000; border-radius: 8px;")
        self.video_label.setMinimumSize(900, 650)
        left_box.addWidget(self.video_label)

        self.sys_log = QPlainTextEdit()
        self.sys_log.setReadOnly(True)
        self.sys_log.setFixedHeight(120)
        self.sys_log.setStyleSheet("background: #111; color: #00ff00; font-family: Consolas;")
        left_box.addWidget(QLabel("系统运行日志:"))
        left_box.addWidget(self.sys_log)
        layout.addLayout(left_box, stretch=3)

        # --- 右边部分：控制看板 ---
        right_box = QVBoxLayout()

        # 模式控制按钮
        self.btn_start = QPushButton("开启实时监控")
        self.btn_batch = QPushButton("批量扫描文件夹")
        self.btn_stop = QPushButton("停止检测")
        for b in [self.btn_start, self.btn_batch, self.btn_stop]:
            b.setFixedHeight(45)
            b.setFont(QFont("微软雅黑", 10, QFont.Bold))
            right_box.addWidget(b)

        self.btn_start.setStyleSheet("background-color: #2e7d32; border-radius: 5px;")
        self.btn_batch.setStyleSheet("background-color: #1565c0; border-radius: 5px;")
        self.btn_stop.setStyleSheet("background-color: #c62828; border-radius: 5px;")

        # 缺陷明细表
        right_box.addWidget(QLabel("📋 缺陷明细 (已过滤 < 0.7):"))
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["缺陷类别", "置信度"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setStyleSheet("background: #252526; gridline-color: #444;")
        right_box.addWidget(self.table)

        # 累计统计
        right_box.addWidget(QLabel("📊 累计发现统计:"))
        self.stats_label = QLabel("无缺陷记录")
        self.stats_label.setStyleSheet("background: #333; padding: 15px; border-radius: 5px; color: #ffcc00;")
        self.stats_label.setFont(QFont("微软雅黑", 11))
        right_box.addWidget(self.stats_label)

        # 阈值控制 (虽然代码写死了0.7，但保留滑块方便您观察)
        right_box.addWidget(QLabel("⚙ 过滤阈值设定:"))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(50, 99)
        self.slider.setValue(70)
        right_box.addWidget(self.slider)
        self.conf_show = QLabel("当前过滤阈值: 0.70")
        right_box.addWidget(self.conf_show)

        layout.addLayout(right_box, stretch=1)

        # 事件
        self.btn_start.clicked.connect(self.start_camera)
        self.btn_stop.clicked.connect(self.stop_all)
        self.btn_batch.clicked.connect(self.batch_process)
        self.slider.valueChanged.connect(self.on_slider_change)

    # --- 逻辑处理 ---
    def add_sys_log(self, msg):
        self.sys_log.appendPlainText(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")

    def on_slider_change(self, val):
        conf = val / 100.0
        self.thread.conf_threshold = conf
        self.conf_show.setText(f"当前过滤阈值: {conf:.2f}")

    def start_camera(self):
        self.thread.running = True
        self.thread.start()
        self.add_sys_log("实时监控已开启...")

    def stop_all(self):
        self.thread.running = False
        self.add_sys_log("检测指令已停止")

    def process_results(self, detections, raw_frame, source_name):
        # 这里的 detections 已经是 DetectionThread 过滤好 >= 0.7 的了
        self.table.setRowCount(len(detections))
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if len(detections) > 0:
            self.video_label.setStyleSheet("border: 3px solid #ff4444; background: #000;")  # 报警红框

            for i, det in enumerate(detections):
                # 1. 更新UI表
                self.table.setItem(i, 0, QTableWidgetItem(det['name']))
                self.table.setItem(i, 1, QTableWidgetItem(f"{det['conf']:.2f}"))

                # 2. 累加统计
                self.stats[det['name']] = self.stats.get(det['name'], 0) + 1

                # 3. 记录CSV日志并保存截图
                snap_name = f"{det['name']}_{int(time.time())}_{i}.jpg"
                snap_path = os.path.join(self.snap_dir, snap_name)

                with open(self.log_file, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([now_str, source_name, det['name'], det['conf'], snap_path])

                cv2.imwrite(snap_path, raw_frame)
        else:
            self.video_label.setStyleSheet("border: 2px solid #444; background: #000;")

        self.update_stats_display()

    def update_stats_display(self):
        if not self.stats: return
        txt = "\n".join([f"· {k}: {v} 次" for k, v in self.stats.items()])
        self.stats_label.setText(txt)

    # 批量处理逻辑
    def batch_process(self):
        dir_path = QFileDialog.getExistingDirectory(self, "选择PCB图片文件夹")
        if not dir_path: return

        files = [f for f in os.listdir(dir_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        self.add_sys_log(f"批量任务开始: 共 {len(files)} 张图片")

        for f in files:
            full_path = os.path.join(dir_path, f)
            frame = cv2.imread(full_path)
            if frame is None: continue

            # 使用当前滑块设定的阈值进行推理
            results = self.thread.model.predict(frame, conf=self.thread.conf_threshold, verbose=False)
            res = results[0]

            # 过滤逻辑
            current_dets = []
            for box in res.boxes:
                conf = float(box.conf[0])
                if conf >= self.thread.conf_threshold:
                    current_dets.append({"name": res.names[int(box.cls[0])], "conf": conf})

            # 处理结果（写日志、存图、统计）
            self.process_results(current_dets, frame, f)

            # UI 实时反馈
            annotated = res.plot()
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            qt_img = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.shape[1] * 3, QImage.Format_RGB888)
            self.update_frame(qt_img)
            QApplication.processEvents()  # 刷新界面防死

        self.add_sys_log("批量处理任务完成！")

    @Slot(QImage)
    def update_frame(self, image):
        self.video_label.setPixmap(QPixmap.fromImage(image).scaled(self.video_label.size(), Qt.KeepAspectRatio))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = PCBInspectorFinal()
    window.show()
    sys.exit(app.exec())