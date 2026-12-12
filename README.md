# Contactless Human Motion Detection using Wi-Fi RSSI and TinyML

A working ESP32-based prototype for detecting human motion by analysing changes in Wi-Fi RSSI (Received Signal Strength Indicator) using a TinyML model.

## Overview

This project explores the possibility of detecting human movement without using a dedicated PIR sensor or camera.

An ESP32 continuously scans for a selected Wi-Fi network and records its RSSI value. Changes in RSSI are collected over a 20-sample window. Statistical features are then extracted from the RSSI changes and provided to a TinyML model running directly on the ESP32.

The model produces a prediction of:
- `MOTION`
- `NO_MOTION`

## System Pipeline

Wi-Fi Signal -> ESP32 RSSI Measurement -> RSSI Change Calculation -> 20-Sample Window -> Feature Extraction -> TinyML Model -> MOTION / NO_MOTION

## Features Used

The current prototype extracts five features from every 20-sample window:

| Feature | Description |
|---|---|
| Average | Average RSSI change across 20 samples |
| Maximum | Maximum RSSI change in the window |
| High Count | Number of changes greater than 3 |
| Very High Count | Number of changes greater than 5 |
| Burst Count | Consecutive RSSI changes greater than 3 |

## Machine Learning & Model Evaluation

The model (`5 -> 8 -> 4 -> 1` MLP with Sigmoid output, `2,508` bytes) was developed in Python and trained on **127 real-world ESP32 RSSI windows** (`81 MOTION`, `46 NO_MOTION`).

- Training, conversion, and testing scripts: `Python_Model/RSSI_TinyML/` (`dataset_builder.py`, `train_tinyml.py`, `convert_model.py`, `test_model.py`,`evaluate.py` )
- Dataset: `Python_Model/RSSI_TinyML/motion_dataset.csv` and `Test_Data/motion_dataset.csv`
- Embedded TinyML model header: `Arduino_Code/03_WiFi_Scan/motion_model.h`

| Evaluation Metric | Score |
|---|---|
| Full-Dataset Training Accuracy (`train_tinyml.py`) | **88.19%** |
| 5-Fold Cross-Validation Accuracy | **87.4%** (`68 TP, 39 TN, 7 FP, 13 FN`) |
| 5-Fold CV Precision | **90.7%** |
| 5-Fold CV Recall | **84.0%** |
| 5-Fold CV F1-Score | **87.2%** |

 *Baseline comparison & data collection:* Majority-class baseline is **63.8%** (`always MOTION`), and a single-feature threshold rule (`high_change_count >= 1`) achieves **86.6%** in-sample accuracy. The 115 new real-world windows were collected indoors across controlled `MOTION` and `NO_MOTION` sessions using a smartphone hotspot and ESP32.


This allows the model to perform inference locally on the ESP32 without requiring cloud processing.


## Hardware

- ESP32 development board
- Wi-Fi access point / smartphone hotspot
- USB cable
- ESP32 onboard LED (`GPIO 2`) / output indicator
- Computer for programming and model development

## Software

- Arduino IDE
- ESP32 Arduino Core (`v3.3.8`)
- `Chirale_TensorFlowLite` (`v2.0.0`, TensorFlow Lite Micro)
- Python
- TensorFlow / TensorFlow Lite


## Project Structure

    WiFi-RSSI-TinyML-Motion-Detection/
      Arduino_Code/
        03_WiFi_Scan/
          03_WiFi_Scan.ino
          motion_model.h
      Python_Model/
        RSSI_TinyML/
          dataset_builder.py
          train_tinyml.py
          convert_model.py
          test_model.py
          evaluate.py
          motion_dataset.csv
          motion_model.tflite
          motion_model.h
          ​train_model.py
​          feature_max.txt
​          feature_min.txt
      Test_Data/
          motion_dataset.csv
      real Images & videos/
      Documentation/
        Project_Documentation.txt
      README.md




## Current Status

The project is currently a working prototype. The complete sensing-to-inference pipeline has been implemented:

1. Wi-Fi RSSI measurement (channel-locked fast scanning)
2. RSSI change calculation
3. Feature extraction
4. TinyML inference on ESP32
5. Motion / no-motion classification
6. ESP32 onboard LED & Serial Monitor output

## Limitations

Wi-Fi RSSI can be affected by environmental and physical factors observed during live ESP32 testing:

- **Two-device signal-path dependency:** Because detection relies on the Wi-Fi link between two devices (the AP/hotspot transmitter and the ESP32 receiver), motion is captured reliably only when movement occurs in front of or across the direct signal zone between those two devices; movement in other areas outside this link zone is generally not detected.
- **Subtle motion sensitivity:** Due to `1 dBm` integer RSSI resolution, very slight or slow movements may not trigger `MOTION`; noticeable movement is required.
- **Ceiling fan interference:** An active ceiling fan in the room causes periodic multipath RF reflections that can occasionally trigger false detections.
- **General environmental factors:** Distance between devices, walls/obstacles, nearby Wi-Fi traffic, and device orientation changes.

Because of these factors, occasional false detections or missed subtle movements can occur. This project is therefore intended as a working prototype rather than a production-grade motion detection system.


## Future Improvements

- Collecting a larger and more diverse dataset across multiple environments
- Tuning decision thresholds and collecting ceiling-fan NO_MOTION samples to reduce false triggers
- Testing different machine learning models and optimising for ESP32 resources
- Improving prediction stability and testing multiple Wi-Fi reference points

## Documentation

Detailed project documentation is available in `Documentation/Project_Documentation.txt`.

## Author

**Supratim Naskar**  
B.Tech – Electronics and Communication Engineering (ECE)

## Project Type

ESP32 + Wi-Fi RSSI + TinyML + Machine Learning


## License

This project is licensed under the MIT License. 


