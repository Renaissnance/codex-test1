from ultralytics import YOLO
from pathlib import Path
import torch

MODEL_PATH = "/home/wzc/yolo_iamge/package-seg/runs/package_seg_best/weights/best.engine"
IMAGE_DIR = "/home/wzc/yolo_iamge/package-seg/images/test"
SAVE_DIR = "/home/wzc/yolo_iamge/package-seg-engine-result"

CONF_THRES = 0.4
PACKAGE_CLASS_ID = 0

model = YOLO(
    MODEL_PATH,
    task="segment"   # ✅ 必须
)

image_list = sorted(Path(IMAGE_DIR).glob("*.jpg"))
print(f"开始 TensorRT 推理，共 {len(image_list)} 张")

for img_path in image_list:
    print(f"处理 {img_path.name}")
    model.predict(
        source=str(img_path),   # ✅ 单张
        conf=CONF_THRES,
        classes=[PACKAGE_CLASS_ID],
        save=True,
        project=SAVE_DIR,
        name="package_only",
        exist_ok=True,
        device=0
    )
    torch.cuda.empty_cache()

print("全部完成")

