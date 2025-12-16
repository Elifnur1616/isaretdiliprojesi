import numpy as np
import os
import random

# --- AYARLAR ---
DATA_PATH = "data/landmarks"
TARGET_ACTION = "agri" # Hangi klasöre bakmak istersin?

# --- DOSYAYI SEÇ VE YÜKLE ---
folder_path = os.path.join(DATA_PATH, TARGET_ACTION)
if not os.path.exists(folder_path):
    print("Hata: Klasör bulunamadı.")
    exit()

files = os.listdir(folder_path)
if not files:
    print("Hata: Klasör boş.")
    exit()

# Rastgele bir dosya seç
file_name = random.choice(files)
full_path = os.path.join(folder_path, file_name)

# Veriyi Yükle
data = np.load(full_path)

# --- RAPORU YAZDIR ---
print(f"\n📊 VERİ ANALİZ RAPORU")
print(f"==========================================")
print(f"📂 Dosya Adı      : {file_name}")
print(f"📐 Veri Boyutu    : {data.shape}")
print(f"   -> {data.shape[0]} satır (Frame/Kare sayısı)")
print(f"   -> {data.shape[1]} sütun (Öznitelik sayısı - 2 el * 21 nokta * 3 koord)")
print(f"==========================================\n")

# --- İLK KARENİN DETAYLI ANALİZİ ---
first_frame = data[0] # Videonun ilk karesini al

print(f"🧐 İLK KARE (FRAME 0) DETAYLARI:")
print(f"------------------------------------------")

# Veri Yapısı: [Sol El (0-62)] + [Sağ El (63-125)]
# Her el: 21 nokta * 3 (x,y,z) = 63 sayı