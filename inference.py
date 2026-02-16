import torch
import torchvision
import numpy as np
import cv2
import os
import time
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

# --- 配置区域 ---
MODEL_TYPE = "yolov8"  # "yolov8" 或 "faster_rcnn"
MODEL_PATH = "runs/pcb/pcb_defect_exp/weights/best.pt"  # 对应模型路径
IMAGE_DIR = "data/test-images"
SAVE_DIR = "inference_results_gradcam"
CONF_THRESHOLD = 0.4
NUM_CLASSES = 7
CLASS_NAMES = ["__background__", "open_circuit", "short_circuit", "mouse_bite", "spur", "copper", "pin_hole"]


# --- 通用热力图绘制函数 ---
def apply_heatmap(image_pil, mask):
    # 将 mask 归一化并转为热力图 (蓝色背景+红色热点)
    heatmap = cv2.applyColorMap(np.uint8(255 * mask), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    img_np = np.array(image_pil)
    # 叠加: 0.5 原图 + 0.5 热力图
    superimposed_img = cv2.addWeighted(img_np, 0.5, heatmap, 0.5, 0)
    return Image.fromarray(superimposed_img)


# --- Faster R-CNN CAM 类 ---
class FasterRCNNCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_cam(self, input_tensor, targets=None):
        self.model.zero_grad()
        if targets:
            output = self.model([input_tensor], targets)
            loss = sum(loss for loss in output.values())
            loss.backward()
        else:
            output = self.model([input_tensor])
            if len(output[0]['scores']) == 0: return None
            output[0]['scores'][0].backward()

        if self.gradients is None: return None
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1).squeeze().cpu().detach().numpy()
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (input_tensor.shape[2], input_tensor.shape[1]))
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


# --- YOLOv8 CAM 类 ---
class YOLOV8CAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_cam(self, input_tensor):
        self.model.zero_grad()
        # 1. 前向传播
        preds = self.model(input_tensor)

        # --- 核心修复：处理 tuple/list 返回值 ---
        # YOLOv8 底层可能返回 (predictions, hidden_states) 形式的元组
        if isinstance(preds, (tuple, list)):
            preds = preds[0]

        # 2. 找到置信度最高的框进行反向传播
        pred_sq = preds.squeeze(0)
        # [4+cls, 8400]
        cls_scores = pred_sq[4:, :]

        if cls_scores.max() < 0.1: return None

        top_score = cls_scores.max()
        top_score.backward()

        if self.gradients is None: return None

        # 3. 生成 CAM
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1).squeeze().cpu().detach().numpy()
        cam = np.maximum(cam, 0)
        # 这里 cam 的尺寸对应 input_tensor (640x640)
        cam = cv2.resize(cam, (input_tensor.shape[2], input_tensor.shape[1]))
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def run_inference():
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    os.makedirs(SAVE_DIR, exist_ok=True)

    image_files = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not image_files:
        print(f"❌ 错误: {IMAGE_DIR} 为空")
        return

    print(f"📦 正在加载 {MODEL_TYPE} 模型: {MODEL_PATH}")

    if MODEL_TYPE == "faster_rcnn":
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)

        ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)
        state_dict = ckpt['model'] if 'model' in ckpt else (
            ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt)
        model.load_state_dict(state_dict)
        model.to(device)
        cam_extractor = FasterRCNNCAM(model, model.backbone.fpn.layer_blocks[3])
    else:
        yolo = YOLO(MODEL_PATH)
        model = yolo.model
        model.to(device)
        # 注册 YOLO 的目标层
        target_layer = model.model[-2]
        cam_extractor = YOLOV8CAM(model, target_layer)

    print(f"🚀 开始处理 {len(image_files)} 张图片...")

    for file_name in image_files:
        img_path = os.path.join(IMAGE_DIR, file_name)
        original_img = Image.open(img_path).convert("RGB")

        cam_mask = None

        if MODEL_TYPE == "faster_rcnn":
            # Faster R-CNN 逻辑
            img_tensor = F.to_tensor(original_img).unsqueeze(0).to(device)
            model.eval()
            with torch.no_grad():
                preds = model(img_tensor)

            if len(preds[0]['boxes']) > 0:
                targets = [{'boxes': preds[0]['boxes'], 'labels': preds[0]['labels']}]
                model.train()
                img_tensor.requires_grad = True
                try:
                    cam_mask = cam_extractor.generate_cam(img_tensor, targets)
                except:
                    pass
                model.eval()

            res_img = original_img.copy()
            if cam_mask is not None: res_img = apply_heatmap(res_img, cam_mask)
            draw = ImageDraw.Draw(res_img)
            for box, score, label in zip(preds[0]['boxes'], preds[0]['scores'], preds[0]['labels']):
                if score > CONF_THRESHOLD:
                    draw.rectangle(box.cpu().numpy(), outline="red", width=3)
                    draw.text((box[0], box[1]), f"{CLASS_NAMES[label]} {score:.2f}", fill="red")

        else:  # YOLOv8 逻辑
            # 1. 专门为 CAM 生成准备一个 640x640 的 Tensor
            # 这样可以避免尺寸对不齐的报错
            img_resized = original_img.resize((640, 640))
            cam_tensor = F.to_tensor(img_resized).unsqueeze(0).to(device)
            cam_tensor.requires_grad = True

            try:
                # 生成基于 640x640 的热力图
                raw_mask = cam_extractor.generate_cam(cam_tensor)

                if raw_mask is not None:
                    # 将热力图拉伸回原图尺寸 (例如 3034x1586)
                    # cv2.resize 使用 (width, height)
                    cam_mask = cv2.resize(raw_mask, original_img.size)
            except Exception as e:
                print(f"⚠️ YOLO CAM 生成失败: {e}")
                cam_mask = None

            # 2. 获取检测框 (使用原图路径，YOLO 会自动处理尺寸)
            results = yolo.predict(img_path, conf=CONF_THRESHOLD, verbose=False)

            # 3. 组合
            if cam_mask is not None:
                res_img = apply_heatmap(original_img, cam_mask)
            else:
                res_img = original_img.copy()

            draw = ImageDraw.Draw(res_img)
            for box in results[0].boxes:
                coords = box.xyxy[0].cpu().numpy()
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                draw.rectangle(coords, outline="red", width=3)
                draw.text((coords[0], coords[1] - 15), f"{results[0].names[cls_id]} {conf:.2f}", fill="red")

        save_path = os.path.join(SAVE_DIR, f"gradcam_{file_name}")
        res_img.save(save_path)
        print(f"✅ 已保存: {file_name}")


if __name__ == "__main__":
    if os.path.exists(IMAGE_DIR):
        run_inference()
    else:
        print(f"请创建 {IMAGE_DIR}")