from PySide6.QtCore import QThread, Signal
import cv2
from ultralytics import YOLO


class DetectionThread(QThread):
    # 定义信号：传回处理后的图像（QImage 格式）和检测到的结果字典
    result_ready = Signal(object, dict)

    def __init__(self, model_path):
        super().__init__()
        self.model = YOLO(model_path)
        self.running = True
        self.source = 0  # 默认摄像头

    def run(self):
        cap = cv2.VideoCapture(self.source)
        while self.running:
            ret, frame = cap.read()
            if not ret: break

            # 1. 执行推理 (35ms 左右)
            results = self.model.predict(frame, conf=0.4, device=0, stream=True)

            for r in results:
                annotated_frame = r.plot()  # 获取画好框的 BGR 图片

                # 2. 统计缺陷信息
                counts = r.boxes.cls.unique().tolist()  # 获取存在的类别 ID

                # 3. 将 BGR 转换为 Qt 能显示的 RGB 格式
                rgb_image = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                self.result_ready.emit(rgb_image, {"count": len(r.boxes)})

        cap.release()