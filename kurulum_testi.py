import cv2
import mediapipe as mp

# Çizim araçlarını ve El modelini hazırlıyoruz
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# Kamerayı başlat (0 genelde laptop kamerasıdır)
cap = cv2.VideoCapture(0)

# MediaPipe modelini başlatıyoruz
with mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
    
    print("Kamera açılıyor, lütfen bekleyin...")
    
    while cap.isOpened():
        ret, frame = cap.read()
        
        # Kamera açılmazsa veya görüntü gelmezse döngüyü kır
        if not ret:
            print("Kameradan görüntü alınamadı!")
            break

        # MediaPipe RGB renk formatını sever, OpenCV ise BGR kullanır.
        # Bu yüzden görüntüyü çeviriyoruz.
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Görüntü üzerinde el tespiti yap
        results = hands.process(image)
        
        # Görüntüyü tekrar eski haline (BGR) çeviriyoruz ki ekranda düzgün görünsün
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Eğer ekranda bir el tespit edildiyse:
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Elin üzerindeki noktaları (iskeleti) çiz
                mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Sonucu ekranda göster
        cv2.imshow('El Tespit Testi (Cikmak icin q tusuna bas)', image)

        # Klavyeden 'q' tuşuna basılırsa çık
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

# Kamerayı ve pencereleri kapat
cap.release()
cv2.destroyAllWindows()