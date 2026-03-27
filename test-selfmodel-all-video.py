# #!/usr/bin/env python3
# # coding=utf-8

# from ultralytics import YOLO
# import cv2
# import time
# import torch
# import os

# # ================== 配置 ==================
# MODEL_PATH = "/home/wzc/yolo_iamge/Cargo_bag_picture/Cargo_bag_all_images/runs/train1/weights/best.pt"
# VIDEO_PATH = "/home/wzc/yolo_iamge/Cargo_bag_video/1.mp4"
# SAVE_PATH  = "/home/wzc/yolo_iamge/Cargo_bag_video/1_result.mp4"

# CONF_THRES = 0.2
# PACKAGE_CLASS_ID = 0
# DEVICE = 0   # 0 = GPU, "cpu" = CPU

# # ================== 加载模型 ==================
# print("[加载模型]")
# model = YOLO(MODEL_PATH)

# # ================== 打开视频 ==================
# cap = cv2.VideoCapture(VIDEO_PATH)
# if not cap.isOpened():
#     raise FileNotFoundError(f"无法打开视频: {VIDEO_PATH}")

# width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
# height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
# fps_in = cap.get(cv2.CAP_PROP_FPS)

# # ================== 视频保存（可选） ==================
# os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
# fourcc = cv2.VideoWriter_fourcc(*"mp4v")
# writer = cv2.VideoWriter(SAVE_PATH, fourcc, fps_in, (width, height))

# # ================== FPS 统计 ==================
# prev_time = time.time()

# print("[开始视频推理]")

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break

#     # YOLO 推理（单帧）
#     results = model.predict(
#         source=frame,
#         conf=CONF_THRES,
#         classes=[PACKAGE_CLASS_ID],
#         device=DEVICE,
#         verbose=False
#     )

#     # 渲染结果
#     annotated_frame = results[0].plot()

#     # FPS 计算
#     curr_time = time.time()
#     fps = 1.0 / (curr_time - prev_time)
#     prev_time = curr_time

#     # 画 FPS
#     cv2.putText(
#         annotated_frame,
#         f"FPS: {fps:.2f}",
#         (20, 40),
#         cv2.FONT_HERSHEY_SIMPLEX,
#         1.0,
#         (0, 255, 0),
#         2
#     )

#     # 显示
#     cv2.imshow("YOLO Video", annotated_frame)

#     # 保存
#     writer.write(annotated_frame)

#     # 释放缓存（防显存慢涨）
#     torch.cuda.empty_cache()

#     # 按 q 退出
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break

# # ================== 清理 ==================
# cap.release()
# writer.release()
# cv2.destroyAllWindows()

# print("处理完成，结果已保存:", SAVE_PATH)


#!/usr/bin/env python3
# coding=utf-8

from ultralytics import YOLO
import cv2
import time
import torch
import os
import signal
import sys

# ================== 配置 ==================
MODEL_PATH = "/home/wzc/yolo_iamge/Cargo_bag_picture/Cargo_bag_all_images/runs/train1/weights/best.pt"
VIDEO_FOLDER = "/home/wzc/yolo_iamge/Cargo_bag_video"
SAVE_FOLDER  = "/home/wzc/yolo_iamge/Cargo_bag_video_result"

CONF_THRES = 0.2
PACKAGE_CLASS_ID = 0
DEVICE = 0   # 0 = GPU, "cpu" = CPU

# ================== 安全退出处理 ==================
def signal_handler(sig, frame):
    print("\n检测到退出信号，正在安全关闭...")
    if 'cap' in globals():
        cap.release()
    if 'writer' in globals():
        writer.release()
    cv2.destroyAllWindows()
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)  # 捕获 Ctrl+C

# ================== 加载模型 ==================
print("[加载模型]")
model = YOLO(MODEL_PATH)

# ================== 遍历视频 ==================
os.makedirs(SAVE_FOLDER, exist_ok=True)

video_files = [f for f in os.listdir(VIDEO_FOLDER) if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))]

for video_name in video_files:
    VIDEO_PATH = os.path.join(VIDEO_FOLDER, video_name)
    SAVE_PATH = os.path.join(SAVE_FOLDER, video_name)

    print(f"[处理视频] {video_name}")

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"无法打开视频: {VIDEO_PATH}, 跳过...")
        continue

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(SAVE_PATH, fourcc, fps_in, (width, height))

    prev_time = time.time()
    cv2.namedWindow("YOLO Video", cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO 推理
        results = model.predict(
            source=frame,
            conf=CONF_THRES,
            classes=[PACKAGE_CLASS_ID],
            device=DEVICE,
            verbose=False
        )

        annotated_frame = results[0].plot()

        # FPS
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time)
        prev_time = curr_time

        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.2f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2
        )

        # 显示
        cv2.imshow("YOLO Video", annotated_frame)

        # 保存
        writer.write(annotated_frame)

        torch.cuda.empty_cache()

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("用户中断视频处理")
            break

    cap.release()
    writer.release()

cv2.destroyAllWindows()
print("所有视频处理完成，结果保存在:", SAVE_FOLDER)







