#!/usr/bin/env python3
# coding=utf-8

from pathlib import Path
import sys
import time

import torch
from ultralytics import YOLO

# ================== 配置 ==================
MODEL_PATH = "/home/wzc/yolo_iamge/package-seg/runs/package_seg_best/weights/best.engine"
IMAGE_DIR = "/home/wzc/yolo_iamge/package-seg/images/test"
SAVE_DIR = "/home/wzc/yolo_iamge/package-seg-engine-result"

CONF_THRES = 0.4
PACKAGE_CLASS_ID = 0
DEVICE = 0
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def main():
    model_path = Path(MODEL_PATH)
    image_dir = Path(IMAGE_DIR)
    save_dir = Path(SAVE_DIR)

    if not model_path.exists():
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    if not image_dir.is_dir():
        raise NotADirectoryError(f"图片目录不存在或不可用: {image_dir}")

    image_list = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not image_list:
        print(f"未找到可处理图片: {image_dir}")
        return

    save_dir.mkdir(parents=True, exist_ok=True)

    print("[加载 TensorRT engine]")
    model = YOLO(str(model_path), task="segment")

    print(f"开始 TensorRT 推理，共 {len(image_list)} 张")
    start_time = time.time()

    for idx, img_path in enumerate(image_list, start=1):
        print(f"[{idx}/{len(image_list)}] 处理: {img_path.name}")
        model.predict(
            source=str(img_path),
            conf=CONF_THRES,
            classes=[PACKAGE_CLASS_ID],
            save=True,
            project=str(save_dir),
            name="package_only",
            exist_ok=True,
            device=DEVICE,
            verbose=False,
        )

    if DEVICE != "cpu" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    cost = time.time() - start_time
    print(f"全部完成，耗时: {cost:.2f}s，结果目录: {save_dir / 'package_only'}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"运行失败: {exc}")
        sys.exit(1)
