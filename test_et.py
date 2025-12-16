import cv2
import numpy as np
import os
import mediapipe as mp
from tensorflow.keras.models import load_model

# --- 1. AYARLAR ---
# BU SIRALAMA ÇOK ÖNEMLİ! model_egitimi.py ile AYNI olmalı (Alfabetik)
actions = np.array(['agri', 'alerji', 'bas_donmesi', 'nefes'])

# Model yükleniyor...
model = load_model('model.h5')

# Renkler (Görsellik için)
colors = [(245,117,16), (117,245,16), (16,117,245), (200,100,200)]

# --- 2. YARDIMCI FONKSİYONLAR ---
def prob_viz(res, actions, input_frame, colors):
    """Ekrana olasılık çubukları çizer"""
    output_frame = input_frame.copy()
    for num, prob in enumerate(res):
        # Çubuk çiz
        cv2.rectangle(output_frame, (0, 60+num*40), (int(prob*100), 90+num*40), colors[num % len(colors)], -1)
        # Yazı yaz
        cv2.putText(output_frame, actions[num], (0, 85+num*40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2, cv2.LINE_AA)
    return output_frame

# MediaPipe Kurulumu
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5)

# --- 3. ANA DÖNGÜ ---
sequence = [] # Son 90 kareyi tutacak hafıza
sentence = [] # Ekrana yazılacak cümle
predictions = []
threshold = 0.7 # %70'ten eminse yazsın

cap = cv2.VideoCapture(0)

print("Kamera açılıyor... Çıkmak için 'q' tuşuna bas.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    # Görüntü İşleme
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    # İskelet Çizimi
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # --- TAHMİN MEKANİZMASI ---
    keypoints = []
    
    # 1. Veriyi Çıkar
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            for lm in hand_landmarks.landmark:
                keypoints.extend([lm.x, lm.y, lm.z])
    
    # 2. Boyut Düzeltme (Padding) - 126 sayıya tamamla
    expected = 126
    current = len(keypoints)
    if current < expected:
        keypoints.extend([0.0] * (expected - current))
    keypoints = keypoints[:expected] # Fazlaysa kırp

    # 3. Listeye Ekle
    sequence.append(keypoints)
    # Sadece son 90 kareyi tut (Bizim model 90 kareyle eğitildi)
    sequence = sequence[-90:]

    # 4. Tahmin Yap (Eğer elimizde 90 kare biriktiyse)
    if len(sequence) == 90:
        res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
        # res -> [0.1, 0.8, 0.05, 0.05] gibi bir çıktı verir (olasılıklar)
        
        predictions.append(np.argmax(res))
        
        # Kararlılık Kontrolü (Son 10 tahmindir aynısını mı söylüyor?)
        if np.unique(predictions[-10:])[0] == np.argmax(res): 
            if res[np.argmax(res)] > threshold: 
                
                # Ekrana Yazma Mantığı
                if len(sentence) > 0: 
                    if actions[np.argmax(res)] != sentence[-1]:
                        sentence.append(actions[np.argmax(res)])
                else:
                    sentence.append(actions[np.argmax(res)])

        if len(sentence) > 5: 
            sentence = sentence[-5:]

        # Olasılıkları Ekrana Çiz (Grafik)
        image = prob_viz(res, actions, image, colors)

    # Yazıyı Ekrana Koy
    cv2.rectangle(image, (0,0), (640, 40), (245, 117, 16), -1)
    cv2.putText(image, ' '.join(sentence), (3,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
    
    cv2.imshow('Isaret Dili Cevirmeni', image)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()