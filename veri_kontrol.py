import numpy as np
import cv2
import os
import random
import mediapipe as mp

# --- AYARLAR ---
DATA_PATH = "data/landmarks"
# Kontrol etmek istediğin hareketin ismini buraya yaz (klasör adı)
TARGET_ACTION = "agri" 

# MediaPipe Bağlantı Haritası (Hangi nokta hangisine bağlı?)
mp_hands = mp.solutions.hands
HAND_CONNECTIONS = mp_hands.HAND_CONNECTIONS

def draw_landmarks_on_image(image, keypoints):
    """Sayısal veriyi alır ve siyah ekrana çizer"""
    height, width, _ = image.shape
    
    # 126 tane sayı var. Bunları (Nokta Sayısı, 3) formatına çevirelim.
    # 21 nokta Sol El + 21 nokta Sağ El = 42 nokta
    # Ancak bizim verimizde 2 el ardışık düz (flatten) halde.
    
    # Önce sol el (ilk 63 sayı), sonra sağ el (son 63 sayı)
    left_hand_data = keypoints[:63]
    right_hand_data = keypoints[63:]
    
    # --- ÇİZİM FONKSİYONU ---
    def plot_hand(data, color_point, color_line):
        points = []
        # Veriyi 3'erli gruplara böl (x, y, z)
        for i in range(0, len(data), 3):
            x = data[i]
            y = data[i+1]
            z = data[i+2] # Derinlik
            
            # Eğer hepsi 0 ise o el yok demektir, çizme
            if x == 0 and y == 0:
                continue
                
            # Normalize (0.0-1.0) veriyi piksele (0-512) çevir
            px, py = int(x * width), int(y * height)
            points.append((px, py))
            
            # Z DEĞERİ (DERİNLİK): 
            # El kameraya yakınsa (z küçükse) nokta BÜYÜK olsun.
            # Z genelde -0.1 ile 0.1 arasında değişir.
            radius = 4
            if z < -0.05: radius = 7 # Çok yakın
            elif z > 0.05: radius = 2 # Uzak
            
            cv2.circle(image, (px, py), radius, color_point, -1)
            
        # Çizgileri Bağla (İskelet oluştur)
        # Not: Bu basit bir görselleştirme, bağlantıları manuel çizmek yerine
        # sadece noktaları gösteriyoruz. Tam iskelet için index takibi gerekir.
        # Görsellik karışmasın diye sadece noktaları ve bilek-parmak uçlarını çiziyoruz.
        return points

    # Sol eli Mavi, Sağ eli Kırmızı çiz
    plot_hand(left_hand_data, (255, 100, 0), (255, 255, 255)) # Mavi tonu (BGR)
    plot_hand(right_hand_data, (0, 100, 255), (255, 255, 255)) # Turuncu tonu

# --- ANA PROGRAM ---
action_path = os.path.join(DATA_PATH, TARGET_ACTION)

if not os.path.exists(action_path):
    print(f"HATA: '{TARGET_ACTION}' klasörü bulunamadı!")
    exit()

files = os.listdir(action_path)
if not files:
    print("Klasör boş!")
    exit()

# Rastgele bir dosya seç
random_file = random.choice(files)
file_path = os.path.join(action_path, random_file)

print(f"İncelenen Dosya: {file_path}")
print("Çıkmak için 'q' tuşuna bas...")

# Veriyi Yükle (.npy dosyasını oku)
sequence_data = np.load(file_path)

# Siyah ekran oluştur (512x512)
canvas = np.zeros((512, 512, 3), dtype=np.uint8)

# VİDEOYU OYNAT
while True:
    for frame_num, frame_keypoints in enumerate(sequence_data):
        # Ekranı temizle (Siyah yap)
        canvas[:] = (0, 0, 0)
        
        # Noktaları çiz
        draw_landmarks_on_image(canvas, frame_keypoints)
        
        # Bilgi Yazısı
        cv2.putText(canvas, f"Hareket: {TARGET_ACTION}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1)
        cv2.putText(canvas, f"Dosya: {random_file}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(canvas, f"Frame: {frame_num}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Açıklama
        cv2.putText(canvas, "Mavi: Sol / Turuncu: Sag", (10, 480), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        cv2.imshow("Veri Gorsellestirme (Ghost Replay)", canvas)
        
        # Animasyon hızı (0.05 sn bekle)
        if cv2.waitKey(50) & 0xFF == ord('q'):
            exit()
            
    # Video bitince başa sarmadan önce biraz bekle
    time_wait = cv2.waitKey(1000)
    if time_wait & 0xFF == ord('q'):
        break
        
cv2.destroyAllWindows()