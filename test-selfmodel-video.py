#!/usr/bin/env python3
# coding=utf-8

from pathlib import Path
import signal
import sys
import time

import cv2
import torch
from ultralytics import YOLO

# ================== 配置 ==================
MODEL_PATH = "/home/wzc/yolo_iamge/Cargo_bag_picture/Cargo_bag_all_images/runs/train1/weights/best.pt"
VIDEO_PATH = "/home/wzc/yolo_iamge/Cargo_bag_video/1.mp4"
SAVE_PATH = "/home/wzc/yolo_iamge/Cargo_bag_video/1_result.mp4"

CONF_THRES = 0.2
PACKAGE_CLASS_ID = 0
DEVICE = 0  # 0 = GPU, "cpu" = CPU
DEFAULT_FPS = 25.0
WINDOW_NAME = "YOLO Video"

cap = None
writer = None


def release_resources():
    global cap, writer
    if cap is not None:
        cap.release()
        cap = None
    if writer is not None:
        writer.release()
        writer = None


def signal_handler(sig, frame):
    print("\n检测到退出信号，正在安全关闭...")
    release_resources()
    cv2.destroyAllWindows()
    sys.exit(0)


def main():
    global cap, writer

    model_path = Path(MODEL_PATH)
    video_path = Path(VIDEO_PATH)
    save_path = Path(SAVE_PATH)

    if not model_path.exists():
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    if not video_path.exists():
        raise FileNotFoundError(f"视频文件不存在: {video_path}")

    print("[加载模型]")
    model = YOLO(str(model_path))

    print("[打开视频]")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS)
    fps_out = fps_in if fps_in and fps_in > 0 else DEFAULT_FPS

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(save_path), fourcc, fps_out, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"无法创建输出视频: {save_path}")

    prev_time = time.time()
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    print("[开始视频推理]")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(
            source=frame,
            conf=CONF_THRES,
            classes=[PACKAGE_CLASS_ID],
            device=DEVICE,
            verbose=False,
        )

        annotated_frame = results[0].plot()

        curr_time = time.time()
        delta = curr_time - prev_time
        fps = 1.0 / delta if delta > 0 else 0.0
        prev_time = curr_time

        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.2f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
        )

        cv2.imshow(WINDOW_NAME, annotated_frame)
        writer.write(annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("用户中断视频处理")
            break

    if DEVICE != "cpu" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"处理完成，结果已保存: {save_path}")


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal_handler)
    try:
        main()
    except Exception as exc:
        print(f"运行失败: {exc}")
        sys.exit(1)
    finally:
        release_resources()
        cv2.destroyAllWindows()
