import os
import cv2

def extract_frames(video_path, output_folder, target_fps=2):
    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    original_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    step = max(int(original_fps / target_fps), 1)

    saved = []
    idx = 0
    save_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if idx % step == 0:
            save_path = os.path.join(output_folder, f"{save_id:05d}.jpg")
            cv2.imwrite(save_path, frame)
            saved.append(save_path)
            save_id += 1

        idx += 1

    cap.release()
    return saved, original_fps, frame_count