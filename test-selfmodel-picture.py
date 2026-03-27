

from ultralytics import YOLO
from pathlib import Path
import torch

# ================== 配置 ==================
MODEL_PATH = "/home/wzc/yolo_iamge/package-seg/runs/package_seg_best/weights/best.pt"
IMAGE_DIR = "/home/wzc/yolo_iamge/package-seg/images/test"
SAVE_DIR = "/home/wzc/yolo_iamge/package-seg-result"

CONF_THRES = 0.4
PACKAGE_CLASS_ID = 0

model = YOLO(MODEL_PATH)

image_list = sorted(Path(IMAGE_DIR).glob("*.jpg"))

for img_path in image_list:
    print(f"处理: {img_path.name}")

    model(
        source=str(img_path),
        conf=CONF_THRES,
        classes=[PACKAGE_CLASS_ID],
        save=True,
        project=SAVE_DIR,
        name="package_only",   # 固定文件夹名
        exist_ok=True,         # ✅ 关键：不自动递增
        device=0
    )

    torch.cuda.empty_cache()

print("全部完成")
