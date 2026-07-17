import cv2
import os

# ✅ Folder where your result videos are saved

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VIDEO_DIR = os.path.join(BASE_DIR, "outputs", "video_results")
SAVE_DIR = os.path.join(VIDEO_DIR, "saved_frames")
os.makedirs(SAVE_DIR, exist_ok=True)

def view_videos(video_dir):
    if not os.path.exists(video_dir):
        print("❌ Video results folder not found!")
        return
    
    videos = [f for f in os.listdir(video_dir) if f.endswith(('.avi', '.mp4'))]
    if not videos:
        print("⚠️ No video files found in:", video_dir)
        return
    
    print(f"🎞️ Found {len(videos)} videos:")
    for i, v in enumerate(videos, 1):
        print(f"{i}. {v}")

    choice = input("\nEnter the video number to view (or press Enter to view all): ")

    if choice.strip().isdigit():
        idx = int(choice.strip()) - 1
        if 0 <= idx < len(videos):
            show_video(os.path.join(video_dir, videos[idx]))
        else:
            print("⚠️ Invalid selection.")
    else:
        for v in videos:
            show_video(os.path.join(video_dir, v))

def show_video(video_path):
    print(f"\n🎬 Playing video: {os.path.basename(video_path)} (Press SPACE to pause/resume, 's' to save frame, 'q' to quit)")
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("❌ Failed to open video:", video_path)
        return

    paused = False
    frame_count = 0

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("✅ Finished:", os.path.basename(video_path))
                break
            frame_count += 1
            cv2.imshow("Traffic Sign Detection - Viewer", frame)

        key = cv2.waitKey(30) & 0xFF

        if key == ord('q'):  # Quit
            print("🛑 User exited early.")
            break
        elif key == ord(' '):  # Pause/Resume
            paused = not paused
            print("⏸️ Paused" if paused else "▶️ Resumed")
        elif key == ord('s') and paused:  # Save frame
            save_path = os.path.join(SAVE_DIR, f"frame_{frame_count}.jpg")
            cv2.imwrite(save_path, frame)
            print(f"💾 Frame saved: {save_path}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    view_videos(VIDEO_DIR)
