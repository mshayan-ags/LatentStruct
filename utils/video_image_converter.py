import cv2
import os

def extract_frames(video_path, output_dir, every_n_frames=30):
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    count = 0
    frame_id = 0
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
        if count % every_n_frames == 0:
            out_path = os.path.join(output_dir, f"frame_{frame_id:05d}.jpg")
            cv2.imwrite(out_path, frame)
            frame_id += 1
        count += 1
    cap.release()

for i in range(1, 12):
    video_path = f"{i}.mp4"
    output_dir = f"./images/video_{i}"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    # Extract frames from the video
    extract_frames(video_path, output_dir, every_n_frames=30)
