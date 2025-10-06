# train_and_run.py
import os
import numpy as np
import pandas as pd
import cv2
import mediapipe as mp
import tensorflow as tf
from tensorflow.keras import layers, models
import pyttsx3
from collections import deque

DATA_DIR = "landmark_dataset"
CLASSES = sorted([f.replace(".csv","") for f in os.listdir(DATA_DIR) if f.endswith(".csv")])
print("Classes found:", CLASSES)

X_list, y_list = [], []
for i, c in enumerate(CLASSES):
    path = os.path.join(DATA_DIR, f"{c}.csv")
    df = pd.read_csv(path)
    if df.shape[0] == 0:
        continue

    features = df.iloc[:, :-1].values.astype(np.float32)
    labels = np.array([i]*features.shape[0])
    X_list.append(features)
    y_list.append(labels)

if len(X_list) == 0:
    raise Exception("دیتاستی پیدا نشد. اول collect_landmarks.py را اجرا کن و نمونه‌ها را ذخیره کن.")

X = np.vstack(X_list)
y = np.concatenate(y_list)
# نرمال‌سازی (اختیاری): مقیاس صفر-یک
X_mean = X.mean(axis=0)
X_std = X.std(axis=0) + 1e-8
X = (X - X_mean) / X_std

y_cat = tf.keras.utils.to_categorical(y, num_classes=len(CLASSES))
print("Loaded dataset:", X.shape, y_cat.shape)

# مدل ساده MLP
model = models.Sequential([
    layers.Input(shape=(X.shape[1],)),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(64, activation="relu"),
    layers.Dense(len(CLASSES), activation="softmax")
])
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()

# آموزش
model.fit(X, y_cat, epochs=30, batch_size=16, validation_split=0.1)

# ذخیره مدل و مقیاس‌ها
model.save("asl_landmark_model.h5")
np.savez("scaler.npz", mean=X_mean, std=X_std)
print("Model saved as asl_landmark_model.h5 and scaler.npz")

# =================================================
# اجرای Live با مدل آموزش‌دیده
# =================================================
engine = pyttsx3.init()
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

model = tf.keras.models.load_model("asl_landmark_model.h5")
scaler = np.load("scaler.npz")
X_mean, X_std = scaler["mean"], scaler["std"]

sentence = ""
letter_queue = deque(maxlen=5)
min_confidence = 0.7

with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.6) as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        letter = ""
        if results.multi_hand_landmarks:
            lm = results.multi_hand_landmarks[0]

            # ✨ رسم اسکلت دست
            mp_drawing.draw_landmarks(
                frame, lm, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=3),
                mp_drawing.DrawingSpec(color=(255,0,0), thickness=2)
            )

            # استخراج ویژگی‌ها
            features = []
            for p in lm.landmark:
                features.extend([p.x, p.y, p.z])
            features = np.array(features, dtype=np.float32).reshape(1, -1)
            features = (features - X_mean) / X_std
            pred = model.predict(features, verbose=0)[0]
            conf = np.max(pred)
            if conf > min_confidence:
                letter = CLASSES[np.argmax(pred)]
                letter_queue.append(letter)

        if len(letter_queue) == letter_queue.maxlen:
            most_common = max(set(letter_queue), key=letter_queue.count)
            if most_common and (sentence == "" or most_common != sentence[-1]):
                sentence += most_common
                letter_queue.clear()

        cv2.putText(frame, f"Letter: {letter}", (10,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0),2)
        cv2.putText(frame, f"Sentence: {sentence}", (10,80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0),2)
        cv2.imshow("ASL Live", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            if sentence:
                try:
                    engine.say(sentence)
                    engine.runAndWait()
                except:
                    print("🔇 pyttsx3 not supported in this environment.")
                sentence = ""
        elif key == ord('c'):
            sentence = ""

cap.release()
cv2.destroyAllWindows()
