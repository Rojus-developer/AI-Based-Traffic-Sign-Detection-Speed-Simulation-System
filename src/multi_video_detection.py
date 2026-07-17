from detection_engine import run_detection
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

video_folder = os.path.join(BASE_DIR, "dataset", "test_videos")
output_folder = os.path.join(BASE_DIR, "outputs", "video_results")

os.makedirs(output_folder, exist_ok=True)

videos = [v for v in os.listdir(video_folder) if v.endswith(".mp4")]

for video in videos:
    input_path = os.path.join(video_folder, video)
    output_path = os.path.join(output_folder, f"processed_{video}")

    print(f"\n🎬 Processing: {video}")
    run_detection(input_path, save_output=True, output_path=output_path)

print("\n✅ All videos processed successfully!")