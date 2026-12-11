import numpy as np
import pandas as pd

# =========================
# LOAD TFLITE MODEL
# =========================

with open("motion_model.tflite", "rb") as f:
    model = f.read()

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

# Same normalization used during training
mean = X.mean(axis=0)
std = X.std(axis=0)

std[std == 0] = 1

# =========================
# CREATE C HEADER
# =========================

with open("motion_model.h", "w") as f:

    f.write("#ifndef MOTION_MODEL_H\n")
    f.write("#define MOTION_MODEL_H\n\n")

    f.write("#include <stdint.h>\n\n")

    # Model size
    f.write(f"const unsigned int motion_model_len = {len(model)};\n\n")

    # Model data
    f.write("const unsigned char motion_model[] = {\n")

    for i, byte in enumerate(model):

        if i % 12 == 0:
            f.write("    ")

        f.write(f"0x{byte:02x}")

        if i != len(model) - 1:
            f.write(", ")

        if i % 12 == 11:
            f.write("\n")

    f.write("\n};\n\n")

    # Feature mean
    f.write("const float feature_mean[5] = {\n")

    for i, value in enumerate(mean):
        f.write(f"    {value:.8f}f")
        if i != 4:
            f.write(",")
        f.write("\n")

    f.write("};\n\n")

    # Feature std
    f.write("const float feature_std[5] = {\n")

    for i, value in enumerate(std):
        f.write(f"    {value:.8f}f")
        if i != 4:
            f.write(",")
        f.write("\n")

    f.write("};\n\n")

    f.write("#endif\n")

print("================================")
print("MODEL CONVERSION SUCCESSFUL!")
print("================================")
print("File: motion_model.h")
print("Model size:", len(model), "bytes")

print("\nFeature Mean:")
print(mean)

print("\nFeature Std:")
print(std)