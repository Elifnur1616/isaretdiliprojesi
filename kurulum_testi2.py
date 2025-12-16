import cv2
import mediapipe as mp
import numpy as np
import os
import time

# ========== AYARLAR ==========
LABELS = ["agri", "nefes", "bas_donmesi", "alerji"]
DATA_PATH = "data/landmarks"
SEQUENCE_LENGTH = 90   # 90 frame ≈ 3 saniye
SAMPLES_PER_LABEL = 3
# ============================

# MediaPipe Hands ve çizim araçları
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,  # İki el algılamayı aktif ettik
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Kamera başlat
cap = cv2.VideoCapture(0)

# Veri klasörlerini oluştur
for label in LABELS:
    label_path = os.path.join(DATA_PATH, label)
    os.makedirs(label_path, exist_ok=True)

# Her etiket için veri toplama
for label in LABELS:
    print(f"\n'{label}' kelimesi için kayıt başlıyor...")
    
    for sample in range(SAMPLES_PER_LABEL):
        sequence = []
        print(f"   Örnek {sample+1}/{SAMPLES_PER_LABEL}")
        time.sleep(2)  # Kullanıcıya hazırlık için bekleme

        while len(sequence) < SEQUENCE_LENGTH:
            ret, frame = cap.read()
            if not ret:
                continue

            # OpenCV BGR -> RGB
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(image)
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            landmarks_all_hands = []

            # Tespit edilen tüm eller
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Landmarkları listeye ekle
                    landmarks = []
                    for lm in hand_landmarks.landmark:
                        landmarks.extend([lm.x, lm.y, lm.z])
                    landmarks_all_hands.append(landmarks)

                    # İskeleti çiz
                    mp_drawing.draw_landmarks(
                        image, hand_landmarks, mp_hands.HAND_CONNECTIONS
                    )

            # Eğer hiç el yoksa boş bir array ekle (iki el için)
            if not landmarks_all_hands:
                landmarks_all_hands = [np.zeros(21*3), np.zeros(21*3)]
            elif len(landmarks_all_hands) == 1:
                landmarks_all_hands.append(np.zeros(21*3))  # İkinci el boş

            # İki el landmarklarını birleştir
            combined = np.concatenate(landmarks_all_hands)
            sequence.append(combined)

            # Bilgilendirici text
            cv2.putText(
                image,
                f"{label} | sample {sample+1}/{SAMPLES_PER_LABEL} | frame {len(sequence)}/{SEQUENCE_LENGTH}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow("Data Collection", image)

            if cv2.waitKey(1) & 0xFF == 27:  # ESC ile çıkış
                break

        # Numpy dosyası olarak kaydet
        np.save(
            os.path.join(DATA_PATH, label, f"{sample}.npy"),
            np.array(sequence)
        )

cap.release()
cv2.destroyAllWindows()