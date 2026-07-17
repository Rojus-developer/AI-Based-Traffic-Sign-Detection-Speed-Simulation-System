import cv2
import pyttsx3
import time

# Initialize the text-to-speech engine (set volume & rate once)
engine = pyttsx3.init()
engine.setProperty("rate", 165)
engine.setProperty("volume", 1.0)

# Mapping each predicted label to an action message
SIGN_ACTIONS = {
    "Speed limit 20": "Reducing speed to 20 kilometres per hour",
    "Speed limit 30": "Reducing speed to 30 kilometres per hour",
    "Speed limit 50": "Reducing speed to 50 kilometres per hour",
    "Speed limit 60": "Adjusting speed to 60 kilometres per hour",
    "Speed limit 80": "Adjusting speed to 80 kilometres per hour",
    "Stop": "Vehicle stopping",
    "No entry": "Restricted zone ahead. Taking diversion",
    "Yield": "Proceed with caution",
    "Priority road": "You have right of way",
    "Go straight": "Continue forward",
    "Turn right": "Prepare to turn right",
    "Turn left": "Prepare to turn left"
}

def simulate_action(label):
    """Return a text message and trigger voice alert for the detected label."""
    message = SIGN_ACTIONS.get(label, f"Detected sign: {label}")
    print(f"🪧 {message}")
    try:
        engine.say(message)
        engine.runAndWait()
    except Exception as e:
        print(f"Voice output error: {e}")
    return message


def display_on_frame(frame, message, color=(0, 255, 0)):
    """Overlay message text on the camera frame."""
    cv2.rectangle(frame, (10, 10), (630, 60), (0, 0, 0), -1)
    cv2.putText(frame, message, (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return frame


if __name__ == "__main__":
    # Quick demo for testing without full model
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        msg = "Testing simulation overlay"
        frame = display_on_frame(frame, msg, (255, 255, 255))
        cv2.imshow("Simulation Preview", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
