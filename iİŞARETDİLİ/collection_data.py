import cv2
import mediapipe as mp
import numpy as np
import os
import time

# ========== AYARLAR ==========
LABELS = ["agri", "nefes", "bas_donmesi", "alerji"]
DATA_PATH = "data/landmarks"
SEQUENCE_LENGTH = 90   # 90 frame ≈ 3 saniye
SAMPLES_PER_LABEL = 20

# ============================

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

for label in LABELS:
    label_path = os.path.join(DATA_PATH, label)
    os.makedirs(label_path, exist_ok=True)

    print(f"\n '{label}' kelimesi için kayıt başlıyor...")

    for sample in range(SAMPLES_PER_LABEL):
        sequence = []

        print(f"   Örnek {sample+1}/{SAMPLES_PER_LABEL}")
        time.sleep(2)

        while len(sequence) < SEQUENCE_LENGTH:
            ret, frame = cap.read()
            if not ret:
                continue

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(image)

            if results.multi_hand_landmarks:
                hand = results.multi_hand_landmarks[0]
                landmarks = []

                for lm in hand.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])

                sequence.append(landmarks)

                # skeleton çiz
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, hand, mp_hands.HAND_CONNECTIONS
                )

            cv2.putText(
                frame,
                f"{label} | sample {sample+1}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.imshow("Data Collection", frame)

            if cv2.waitKey(1) & 0xFF == "q":
                break

        np.save(
            os.path.join(label_path, f"{sample}.npy"),
            np.array(sequence)
        )

cap.release()
cv2.destroyAllWindows()