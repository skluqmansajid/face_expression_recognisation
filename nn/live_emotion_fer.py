"""
Lightweight real-time emotion detector using OpenCV + fer
Detects faces from webcam and shows the dominant emotion (maps to angry/happy/sad when possible).

Usage:
    python live_emotion_fer.py

Requirements in README / requirements.txt
"""

import cv2
import numpy as np
from fer.fer import FER

# Emotions to highlight
EMOTIONS = {"angry", "happy", "sad"}

def main(cam_index=0, width=640):
    detector = FER(mtcnn=False)  # Lightweight (no MTCNN)

    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # Resize helper
    def resize_frame(frame, w=width):
        h = int(frame.shape[0] * w / frame.shape[1])
        return cv2.resize(frame, (w, h))

    print("Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = resize_frame(frame, width)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # detect_emotions returns list of {'box': (x, y, w, h), 'emotions': {label: score}}
        faces = detector.detect_emotions(rgb)

        for face in faces:
            (x, y, w, h) = face["box"]
            emotions = face["emotions"]

            # choose dominant emotion among interest set if available
            best_emotion = max(emotions, key=emotions.get)
            score = emotions[best_emotion]
            label = best_emotion

            # If dominant emotion is not one of our three, pick the highest among our three
            if best_emotion not in EMOTIONS:
                # Find max among our interest set
                subset = {k: emotions.get(k, 0.0) for k in EMOTIONS}
                chosen = max(subset, key=subset.get)
                if subset[chosen] > 0.1:  # threshold to avoid spurious labels
                    label = chosen
                    score = subset[chosen]
                else:
                    # leave the original top label but mark as neutral-like
                    label = best_emotion

            # Drawing
            color = (0, 255, 0)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            text = f"{label} {score:.2f}"
            cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow("Live Emotion (fer)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
