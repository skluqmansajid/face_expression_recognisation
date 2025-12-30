# face_expression_recognisation
Lightweight real-time facial emotion recognition system using Python and OpenCV. Detects Angry, Happy, and Sad emotions from live webcam input with confidence scores, optimized for CPU-only execution.

## 🧠 Detected Emotions (Live Webcam Output)

### 😊 Happy
<img width="720" height="652" alt="happy" src="https://github.com/user-attachments/assets/fa1a5220-abfa-498a-9f09-bfb8e7105db8" />

**Description:**  
The system correctly identifies a *happy* facial expression based on features such as a raised lip corner, relaxed eyes, and overall positive facial muscle activation. A confidence score is displayed to indicate prediction certainty.

---

### 😠 Angry
<img width="832" height="653" alt="angry" src="https://github.com/user-attachments/assets/9f78e485-5da6-49f4-923e-527bc546985e" />

**Description:**  
The *angry* emotion is detected by observing facial tension, furrowed eyebrows, and tightened lips. The bounding box highlights the detected face along with the predicted emotion label.

---

### 😲 Surprise
<img width="817" height="617" alt="surprise" src="https://github.com/user-attachments/assets/05aec56e-399a-40ce-b122-62f82ac1099b" />

**Description:**  
The model detects *surprise* through widened eyes, raised eyebrows, and an open mouth. This emotion often appears briefly and is identified in real time during sudden facial changes.

---

### 😢 Sad
<img width="725" height="570" alt="sad" src="https://github.com/user-attachments/assets/85f00e1c-c87b-451c-a1b3-0e40b29ea7cd" />

**Description:**  
The *sad* emotion is recognized based on drooping eyelids, downward lip movement, and reduced facial muscle activity. The system assigns a confidence score reflecting prediction reliability.

---

## 🎯 Features
- 🎥 Live webcam emotion detection
- 🙂 Detects Angry, Happy, Sad
- 📊 Confidence score display
- 🧠 Uses `fer` (plug-and-play)
- 💻 CPU-only execution

---

## 🚀 Quick Start

Run the project locally in a few minutes.

```bash
# 1. Clone the repository
git clone https://github.com/your-username/face-expression-recognition.git
cd face-expression-recognition

# 2. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux / macOS

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the application
python live_emotion_fer.py

👤 Author
Shaik Luqman Sajid
B.Tech – Computer Science and Engineering
Amrita Vishwa Vidyapeetham
