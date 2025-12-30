# Lightweight Real-Time Emotion Recognition (Angry / Happy / Sad)

⚡ Small Python demo that performs *live* emotion recognition from your webcam.

Features
- Real-time webcam inference using OpenCV + `fer` (simple to set up)
- Highlights faces and displays an emotion label and confidence score
- Intended to be easy and light to run on CPU

Quick start ✅
1. Create a virtual environment (recommended):
   - python -m venv venv
   - venv\Scripts\activate (Windows)
2. Install dependencies:
   - pip install -r requirements.txt
3. Run the demo:
   - python live_emotion_fer.py

Notes & tips 💡
- The script uses the `fer` package (it may pull in TensorFlow). If you need a truly minimal dependency set, I can provide an experimental MediaPipe-based heuristic alternative (lighter but less accurate).
- Press `q` to quit the webcam window.

Extending the project 🔧
- Improve accuracy by fine-tuning a small model on FER2013 / your own data.
- Add a GUI, record results, or stream results over a web socket.

If you want, I can:
- Add a MediaPipe heuristic script (no TensorFlow) for an ultra-lightweight version
- Help you bundle everything into a single executable

---
Created: Lightweight demo for live emotion recognition
