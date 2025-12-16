import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from tensorflow.keras.models import load_model

# --- AYARLAR ---
DATA_PATH = os.path.join('data', 'landmarks')
actions = np.array(['agri', 'alerji', 'bas_donmesi', 'nefes']) # Sıralama önemli!
sequence_length = 90

# Modeli Yükle
model = load_model('model.h5')

# Test Verilerini Hazırla (Eğitimdeki gibi)
sequences, labels = [], []
label_map = {label:num for num, label in enumerate(actions)}

print("Veriler analiz için yükleniyor...")
for action in actions:
    action_path = os.path.join(DATA_PATH, action)
    for file_name in os.listdir(action_path):
        if file_name.endswith('.npy'):
            window = np.load(os.path.join(action_path, file_name))
            if window.shape[0] == sequence_length:
                sequences.append(window)
                labels.append(label_map[action])

X = np.array(sequences)
y_true = np.array(labels)

# --- TAHMİN YAP ---
print("Model tahmin yapıyor...")
y_pred_probs = model.predict(X)
y_pred = np.argmax(y_pred_probs, axis=1)

# --- GÖRSELLEŞTİRME ---
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10, 7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=actions, yticklabels=actions)
plt.title('Model Performansı (Confusion Matrix)')
plt.ylabel('Gerçek Olan (Doğrusu)')
plt.xlabel('Modelin Tahmini')
plt.show()