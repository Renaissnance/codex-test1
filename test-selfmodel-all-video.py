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
VIDEO_FOLDER = "/home/wzc/yolo_iamge/Cargo_bag_video"
SAVE_FOLDER = "/home/wzc/yolo_iamge/Cargo_bag_video_result"

CONF_THRES = 0.2
PACKAGE_CLASS_ID = 0
DEVICE = 0  # 0 = GPU, "cpu" = CPU
DEFAULT_FPS = 25.0
WINDOW_NAME = "YOLO Video"
VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv")

cap = None
writer = None
stop_all = False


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


def process_one_video(model, video_path, save_path):
    global cap, writer, stop_all

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"无法打开视频: {video_path}, 跳过...")
        release_resources()
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS)
    fps_out = fps_in if fps_in and fps_in > 0 else DEFAULT_FPS

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(save_path), fourcc, fps_out, (width, height))
    if not writer.isOpened():
        print(f"无法创建输出视频: {save_path}, 跳过...")
        release_resources()
        return

    prev_time = time.time()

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
            stop_all = True
            break

    release_resources()


def main():
    model_path = Path(MODEL_PATH)
    video_folder = Path(VIDEO_FOLDER)
    save_folder = Path(SAVE_FOLDER)

    if not model_path.exists():
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    if not video_folder.is_dir():
        raise NotADirectoryError(f"视频目录不存在或不可用: {video_folder}")

    print("[加载模型]")
    model = YOLO(str(model_path))

    save_folder.mkdir(parents=True, exist_ok=True)
    video_files = sorted(p for p in video_folder.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES)

    if not video_files:
        print(f"未找到可处理视频: {video_folder}")
        return

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    for idx, video_path in enumerate(video_files, start=1):
        if stop_all:
            break

        save_path = save_folder / f"{video_path.stem}.mp4"
        print(f"[{idx}/{len(video_files)}] 处理视频: {video_path.name}")
        process_one_video(model, video_path, save_path)

        if DEVICE != "cpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"所有视频处理完成，结果保存在: {save_folder}")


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
