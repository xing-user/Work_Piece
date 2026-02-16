from ultralytics import YOLO

model = YOLO("runs/pcb/pcb_defect_exp/weights/best.pt")
# format="onnx" 是必须的，opset=12 通常兼容性最好
model.export(format="onnx", opset=12, simplify=True)