import cv2
from pathlib import Path

RAW_DIR = Path("data/raw_videos")
OUT_DIR = Path("data/frames")

VIDEO_ROLES = {
    "8968356-hd_1920_1080_30fps.mp4": "train",
    "5382494-uhd_3840_2160_24fps.mp4": "train",
    "3405804-uhd_3840_2160_30fps.mp4": "train",
    "8457857-uhd_3840_2160_24fps.mp4": "train",
    "13722965_2160_3840_30fps.mp4": "eval",
    "5200370-uhd_3840_2160_30fps.mp4": "eval",
}


TARGET_FPS = {
    "train": 1.5,
    "eval": 5.0,
}


def extract_frames():
    for filename, role in VIDEO_ROLES.items():
        video_path = RAW_DIR / filename
        if not video_path.exists():
            print(f"[SKIP] Not found: {video_path}")
            continue

        cap = cv2.VideoCapture(str(video_path))
        orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = total_frames / orig_fps

        step = max(1, round(orig_fps / TARGET_FPS[role]))
        save_dir = OUT_DIR / role
        save_dir.mkdir(parents=True, exist_ok=True)

        clip_id = filename.split("-")[0].split("_")[0]
        frame_idx = 0
        saved_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % step == 0:
                out_name = f"{clip_id}_f{frame_idx:06d}.jpg"
                cv2.imwrite(
                    str(save_dir / out_name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]
                )
                saved_count += 1

            frame_idx += 1

        cap.release()
        print(
            f"[{role.upper()}] {filename} | {width}x{height} | "
            f"{orig_fps:.1f} fps | {duration_sec:.1f}s -> saved {saved_count} frames (every {step}th)"
        )


if __name__ == "__main__":
    extract_frames()
