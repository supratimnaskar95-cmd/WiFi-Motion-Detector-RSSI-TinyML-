import pandas as pd
import numpy as np
import tensorflow as tf

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv("motion_dataset.csv")

features = [
    "average_change",
    "max_change",
    "high_change_count",
    "very_high_count",
    "burst_count"
]

X = df[features].values.astype(np.float32)

# NO_MOTION = 0
# MOTION = 1
y = np.array([
    1 if label == "MOTION" else 0
    for label in df["label"]
], dtype=np.float32)

# =========================
# NORMALIZE FEATURES
# =========================

mean = X.mean(axis=0)
std = X.std(axis=0)

std[std == 0] = 1

X = (X - mean) / std

# =========================
# TINY MODEL
# =========================

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(5,)),
    tf.keras.layers.Dense(8, activation="relu"),
    tf.keras.layers.Dense(4, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# =========================
# TRAIN
# =========================

print("================================")
print("       TINYML MODEL TRAINING")
print("================================")

history = model.fit(
    X,
    y,
    epochs=200,
    batch_size=4,
    verbose=0,
    shuffle=True
)

# =========================
# TRAINING ACCURACY
# =========================

loss, accuracy = model.evaluate(X, y, verbose=0)

print("Training Accuracy:",
      round(accuracy * 100, 2), "%")

# =========================
# PREDICTIONS
# =========================

predictions = model.predict(X, verbose=0)

print("\n================================")
print("        PREDICTIONS")
print("================================")

for i in range(len(X)):

    predicted = 1 if predictions[i][0] >= 0.5 else 0

    actual_label = "MOTION" if y[i] == 1 else "NO_MOTION"
    predicted_label = "MOTION" if predicted == 1 else "NO_MOTION"

    print(
        f"Sample {i+1}: "
        f"Actual={actual_label} | "
        f"Predicted={predicted_label}"
    )

# =========================
# CONVERT TO TFLITE
# =========================

converter = tf.lite.TFLiteConverter.from_keras_model(model)

tflite_model = converter.convert()

with open("motion_model.tflite", "wb") as f:
    f.write(tflite_model)

print("\n================================")
print("TFLITE MODEL CREATED!")
print("================================")
print("File: motion_model.tflite")