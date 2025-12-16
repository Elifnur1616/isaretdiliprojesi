import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

DATA_PATH = "data"
labels = os.listdir(DATA_PATH)

X = []
y = []

for label in labels:
    label_path = os.path.join(DATA_PATH, label)
    for file in os.listdir(label_path):
        data = np.load(os.path.join(label_path, file))
        X.append(data)
        y.append(label)

X = np.array(X)
y = np.array(y)

# Label encode
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
y_cat = to_categorical(y_encoded)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.2, random_state=42
)

print("X shape:", X.shape)
print("y shape:", y_cat.shape)
print("Sınıflar:", encoder.classes_)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

model = Sequential([
    Dense(128, activation="relu", input_shape=(63,)),
    Dropout(0.3),
    Dense(64, activation="relu"),
    Dense(len(encoder.classes_), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=30,
    batch_size=8
)

model.save("sign_model.h5")
np.save("labels.npy", encoder.classes_)