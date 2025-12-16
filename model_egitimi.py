import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import TensorBoard

# --- 1. AYARLAR (Senin Verilerine Göre Güncelledim) ---
DATA_PATH = os.path.join('data', 'landmarks') 

# Klasör isimlerin neyse BURAYA AYNISINI yazmalısın. 
# Ekran görüntüne göre sıralama yaptım:
actions = np.array(['agri', 'alerji', 'bas_donmesi', 'nefes'])

# Ekran görüntünde (90, 126) gördüğüm için burayı 90 yapıyorum!
sequence_length = 90 

# --- 2. VERİLERİ YÜKLEME ve MATRİS YAPMA ---
label_map = {label:num for num, label in enumerate(actions)}
# Örn: {agri:0, alerji:1, bas_donmesi:2, nefes:3}

sequences, labels = [], []

print("Dosyalar okunuyor ve büyük matris oluşturuluyor...")

for action in actions:
    # Her klasörün içine gir
    action_path = os.path.join(DATA_PATH, action)
    if not os.path.exists(action_path):
        print(f"UYARI: {action} klasörü bulunamadı!")
        continue
        
    # Klasördeki tüm .npy dosyalarını listele
    file_list = os.listdir(action_path)
    
    for file_name in file_list:
        if file_name.endswith('.npy'):
            # Dosyayı yükle
            window = np.load(os.path.join(action_path, file_name))
            
            # BOYUT KONTROLÜ (Çok Önemli)
            # Eğer veri 90 kareden az veya çoksa, modele sokamayız.
            if window.shape[0] == sequence_length:
                sequences.append(window)
                labels.append(label_map[action])
            else:
                print(f"Atlanan dosya (Boyut uyumsuz): {file_name} -> {window.shape}")

# İşte sorduðun "Matris Haline Getirme" işlemi burada otomatik yapılıyor:
X = np.array(sequences)
y = to_categorical(labels).astype(int)

print(f"==========================================")
print(f"Toplam Veri Sayısı: {X.shape[0]} video")
print(f"Veri Şekli (X): {X.shape}") # (Video Sayısı, 90, 126) olmalı
print(f"==========================================")

# Eğitim ve Test verisi olarak ayır (%5 test, %95 eğitim)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.05, random_state=42)

# --- 3. MODEL MİMARİSİ (BEYİN) ---
model = Sequential()

# LSTM Katmanları (Zaman serisi ve hareket analizi için)
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(sequence_length, 126)))
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(LSTM(64, return_sequences=False, activation='relu'))

# Karar Katmanları
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))

# Çıktı Katmanı (Hareket sayısı kadar nöron)
model.add(Dense(actions.shape[0], activation='softmax'))

# Modeli Derle
model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

# --- 4. EĞİTİMİ BAŞLAT ---
print("\nEğitim Başlıyor... Arkanı yaslan ve izle! 🚀")
model.fit(X_train, y_train, epochs=150, callbacks=[TensorBoard(log_dir='logs')])

# --- 5. KAYDET ---
model.save('model.h5')
print("\nTAMAMLANDI! Model 'model.h5' olarak kaydedildi.")