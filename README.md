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

## Machine Learning

The model was developed using Python and trained using collected RSSI motion data.

- Training, conversion, and testing scripts: `Python_Model/RSSI_TinyML/` (`dataset_builder.py`, `train_tinyml.py`, `convert_model.py`, `test_model.py`)
- Dataset: `Python_Model/RSSI_TinyML/motion_dataset.csv` and `Test_Data/`
- Embedded TinyML model header: `Arduino_Code/03_WiFi_Scan/motion_model.h`

This allows the model to perform inference locally on the ESP32 without requiring cloud processing.

## Hardware

- ESP32 development board
- Wi-Fi access point / smartphone hotspot
- USB cable
- ESP32 onboard LED (`GPIO 2`) / output indicator
- Computer for programming and model development

## Software

- Arduino IDE
- ESP32 Arduino Core
- Python
- TensorFlow / TensorFlow Lite
- TensorFlow Lite Micro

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
          motion_dataset.csv
          motion_model.tflite
          motion_model.h
      Test_Data/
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

Wi-Fi RSSI can be affected by environmental conditions such as:
- Human movement and distance
- Walls and obstacles
- Other people moving nearby
- Wi-Fi traffic and multipath propagation
- Device orientation and surrounding environment changes

Because of these factors, occasional false detections can occur. This project is therefore intended as a working prototype rather than a production-grade motion detection system.

## Future Improvements

- Collecting a larger and more diverse dataset across multiple environments
- Quantitative accuracy evaluation (confusion matrix, precision, recall, F1-score)
- Testing different machine learning models and optimising for ESP32 resources
- Improving prediction stability and testing multiple Wi-Fi reference points

## Documentation

Detailed project documentation is available in `Documentation/Project_Documentation.txt`.

## Author

**Supratim Naskar**  
B.Tech – Electronics and Communication Engineering (ECE)

## Project Type

ESP32 + Wi-Fi RSSI + TinyML + Machine Learning

*Prototype note: The current prototype demonstrates approximately 85% reliable motion classification during informal observation. A formal quantitative accuracy evaluation has not yet been performed.*
