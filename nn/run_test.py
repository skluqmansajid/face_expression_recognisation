"""Quick headless test: Import packages and check camera access"""
import cv2
import sys

print("Python executable:", sys.executable)
print("cv2 version:", cv2.__version__)

try:
    import fer
    print("fer available", getattr(fer, '__version__', 'unknown'))
except Exception as e:
    print("fer import error:", e)

cap = cv2.VideoCapture(0)
print("camera opened:", cap.isOpened())
if cap.isOpened():
    ret, frame = cap.read()
    print("read frame:", ret, "shape=" + str(frame.shape) if ret else "")
    cap.release()
else:
    print("could not open camera (may be in use or inaccessible)")

print("done")
