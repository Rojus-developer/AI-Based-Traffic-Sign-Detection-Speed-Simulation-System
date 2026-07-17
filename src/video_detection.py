from detection_engine import run_detection
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

video_path = os.path.join(BASE_DIR, "dataset", "sample_video.mp4")
output_path = os.path.join(BASE_DIR, "outputs", "processed_sample_video.mp4")

if __name__ == "__main__":
    run_detection(video_path, save_output=True, output_path=output_path)