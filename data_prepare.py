import os
import json
import shutil
import random
from glob import glob

# --- 配置区 ---
classes = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]
raw_data_path = "datasets/pcb_raw"  # 你的原始数据路径
save_base = "datasets/pcb_data"  # 转换后存放的路径


def convert_labelme_to_yolo(json_file, save_path):
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    w, h = data['imageWidth'], data['imageHeight']

    txt_content = []
    for shape in data['shapes']:
        label = shape['label']
        if label not in classes: continue
        cls_id = classes.index(label)
        p = shape['points']
        # 计算归一化坐标
        x_cnt = (p[0][0] + p[1][0]) / 2 / w
        y_cnt = (p[0][1] + p[1][1]) / 2 / h
        wid = abs(p[1][0] - p[0][0]) / w
        hei = abs(p[1][1] - p[0][1]) / h
        txt_content.append(f"{cls_id} {x_cnt:.6f} {y_cnt:.6f} {wid:.6f} {hei:.6f}")

    with open(save_path, 'w') as f:
        f.write("\n".join(txt_content))


# --- 执行拆分与转换 ---
files = [os.path.splitext(os.path.basename(x))[0] for x in glob(f"{raw_data_path}/*.json")]
random.shuffle(files)
split = int(len(files) * 0.8)

for i, name in enumerate(files):
    subset = "train" if i < split else "val"
    # 创建目录
    os.makedirs(f"{save_base}/images/{subset}", exist_ok=True)
    os.makedirs(f"{save_base}/labels/{subset}", exist_ok=True)

    # 复制图片
    shutil.copy(f"{raw_data_path}/{name}.jpg", f"{save_base}/images/{subset}/{name}.jpg")
    # 转换并保存标签
    convert_labelme_to_yolo(f"{raw_data_path}/{name}.json", f"{save_base}/labels/{subset}/{name}.txt")

print("数据准备完成！")