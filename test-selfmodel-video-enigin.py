#!/usr/bin/env python3
# coding=utf-8

from ultralytics import YOLO
import cv2
import time
import torch
import os

# ================== 配置 ==================
MODEL_PATH = "/home/wzc/yolo_iamge/package-seg/runs/package_seg_best/weights/best.engine"
VIDEO_PATH = "/home/wzc/yolo_iamge/video/package3.mp4"
SAVE_PATH  = "/home/wzc/yolo_iamge/package3-result.mp4"

CONF_THRES = 0.2
PACKAGE_CLASS_ID = 0
DEVICE = 0

# ================== 加载 TensorRT 模型 ==================
print("[加载 TensorRT engine]")
model = YOLO(
    MODEL_PATH,
    task="segment"   # ✅ TensorRT 必须显式指定
)

# ================== 打开视频 ==================
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError(f"无法打开视频: {VIDEO_PATH}")

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps_in = cap.get(cv2.CAP_PROP_FPS)

# ================== 保存视频 ==================
os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(SAVE_PATH, fourcc, fps_in, (w, h))

# ================== FPS ==================
prev_time = time.time()

print("[开始 TensorRT 视频推理]")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # TensorRT 单帧推理（⚠️ 关键）
    results = model.predict(
        source=frame,
        conf=CONF_THRES,
        classes=[PACKAGE_CLASS_ID],
        device=DEVICE,
        verbose=False
    )

    # 渲染
    annotated = results[0].plot()

    # FPS
    curr_time = time.time()
    fps = 1.0 / (curr_time - prev_time)
    prev_time = curr_time

    cv2.putText(
        annotated,
        f"FPS: {fps:.2f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2
    )

    cv2.imshow("TensorRT-SEG", annotated)
    writer.write(annotated)

    torch.cuda.empty_cache()

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
writer.release()
cv2.destroyAllWindows()

print("TensorRT 视频推理完成，结果保存到:", SAVE_PATH)

