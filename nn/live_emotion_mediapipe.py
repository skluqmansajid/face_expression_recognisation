"""
Experimental lightweight emotion heuristic using MediaPipe Face Mesh.
- No TensorFlow required
- Uses simple rules on mouth and eyebrow positions to decide: happy / angry / sad / neutral

Usage:
    pip install mediapipe opencv-python numpy
    python live_emotion_mediapipe.py

Notes: This is heuristic-based and will be less accurate than a trained model but runs fast on CPU.
"""

import cv2
import mediapipe as mp
import numpy as np

# Landmark indices (MediaPipe Face Mesh) commonly used:
LM = {
    "mouth_left": 61,
    "mouth_right": 291,
    "top_lip": 13,
    "bottom_lip": 14,
    "left_eye": 33,
    "right_eye": 263,
    "left_eyebrow": 105,
    "right_eyebrow": 334,
}

# Tunable thresholds (may need calibration per camera/face size)
THRESHOLDS = {
    "smile_width": 0.36,       # normalized mouth width to face width
    "mouth_open": 0.06,        # normalized mouth open
    "brow_close": 0.02,        # eyebrow- eye vertical distance small => angry
    "sad_drop": 0.01,          # mouth corners below center => sad
}

mp_face_mesh = mp.solutions.face_mesh


def norm_dist(a, b, w, h):
    return np.linalg.norm(np.array(a) - np.array(b)) / max(w, h)


def classify_from_landmarks(landmarks, img_w, img_h):
    # Convert normalized landmarks to pixel coords
    pts = [(int(l.x * img_w), int(l.y * img_h)) for l in landmarks]

    x_coords = [p[0] for p in pts]
    y_coords = [p[1] for p in pts]
    face_w = max(x_coords) - min(x_coords)
    face_h = max(y_coords) - min(y_coords)
    if face_w == 0 or face_h == 0:
        return "neutral", 0.0

    ml = pts[LM["mouth_left"]]
    mr = pts[LM["mouth_right"]]
    top = pts[LM["top_lip"]]
    bot = pts[LM["bottom_lip"]]
    le = pts[LM["left_eye"]]
    re = pts[LM["right_eye"]]
    lb = pts[LM["left_eyebrow"]]
    rb = pts[LM["right_eyebrow"]]

    mouth_w = norm_dist(ml, mr, face_w, face_h)
    mouth_open = norm_dist(top, bot, face_w, face_h)

    # eyebrow distance to eyes (lower eyebrow -> smaller vertical gap)
    brow_eye_l = (lb[1] - le[1]) / face_h
    brow_eye_r = (rb[1] - re[1]) / face_h
    brow_gap = (brow_eye_l + brow_eye_r) / 2.0

    # mouth corners relative position to mouth center (y-direction)
    mouth_center_y = (top[1] + bot[1]) / 2
    corner_drop = ((ml[1] + mr[1]) / 2 - mouth_center_y) / face_h

    # simple rules
    if mouth_w > THRESHOLDS["smile_width"] or (mouth_open > THRESHOLDS["mouth_open"] and mouth_w > 0.32):
        return "happy", float(min(1.0, mouth_w / 0.5))

    if brow_gap < THRESHOLDS["brow_close"]:
        return "angry", float(min(1.0, (THRESHOLDS["brow_close"] - brow_gap) / THRESHOLDS["brow_close"]))

    if corner_drop > THRESHOLDS["sad_drop"]:
        return "sad", float(min(1.0, corner_drop / 0.05))

    return "neutral", 0.0


def main(cam_index=0):
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    with mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=2,
                               refine_landmarks=True, min_detection_confidence=0.5) as face_mesh:
        print("Press 'q' to quit")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = face_mesh.process(rgb)

            if result.multi_face_landmarks:
                for face_landmarks in result.multi_face_landmarks:
                    label, score = classify_from_landmarks(face_landmarks.landmark, w, h)

                    # find bounding box for drawing
                    xs = [lm.x for lm in face_landmarks.landmark]
                    ys = [lm.y for lm in face_landmarks.landmark]
                    x1, y1 = int(min(xs) * w), int(min(ys) * h)
                    x2, y2 = int(max(xs) * w), int(max(ys) * h)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)
                    cv2.putText(frame, f"{label} {score:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)

            cv2.imshow("Emotion (MediaPipe heuristic)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
