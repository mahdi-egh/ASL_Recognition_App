import cv2
import mediapipe as mp
import numpy as np
import os
import pandas as pd
from datetime import datetime
import string

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# کلاس‌ها: A تا Z
CLASSES = list(string.ascii_uppercase)
OUT_DIR = "landmark_dataset"
os.makedirs(OUT_DIR, exist_ok=True)

# برای هر کلاس یک فایل CSV بساز
for c in CLASSES:
    path = os.path.join(OUT_DIR, f"{c}.csv")
    if not os.path.exists(path):
        cols = [f"f{i}" for i in range(63)] + ["label"]
        pd.DataFrame(columns=cols).to_csv(path, index=False)

print("راهنما: برای ذخیره نمونه‌ها کلید حرف مربوطه را بزن. برای خروج 'q' را بزن.")
print("مثال: برای کلاس A کلید 'a' را بزن، برای B کلید 'b' را بزن.")

cap = cv2.VideoCapture(0)
with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.6) as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        cv2.putText(frame, "Press a letter key (A-Z), 'q' to quit", (10,30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        cv2.imshow("Collect Landmarks", frame)
        key = cv2.waitKey(1) & 0xFF

        # خروج با q کوچک
        if key == ord('q'):
            break

        # اگر کلیدی مربوط به یک کلاس زده شد
        if results.multi_hand_landmarks:
            k = chr(key) if key != 255 else None
            if k and k.lower() in [c.lower() for c in CLASSES]:
                idx = [c.lower() for c in CLASSES].index(k.lower())
                lm = results.multi_hand_landmarks[0]
                features = []
                for p in lm.landmark:
                    features.extend([p.x, p.y, p.z])
                features = np.array(features, dtype=np.float32)
                row = list(features) + [CLASSES[idx]]
                df_path = os.path.join(OUT_DIR, f"{CLASSES[idx]}.csv")
                pd.DataFrame([row]).to_csv(df_path, mode='a', header=False, index=False)
                print(f"[{datetime.now().strftime('%H:%M:%S')}] Saved sample for {CLASSES[idx]}.")

cap.release()
cv2.destroyAllWindows()
