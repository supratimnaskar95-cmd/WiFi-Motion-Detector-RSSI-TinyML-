#include <WiFi.h>
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "motion_model.h"

const char* TARGET_SSID = "YOUR_WIFI_SSID";

#define LED_PIN 2
#define WINDOW_SIZE 20

// ===== TFLite Micro Setup =====
constexpr int kTensorArenaSize = 8 * 1024;
uint8_t tensor_arena[kTensorArenaSize];

const tflite::Model* tflModel = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* inputTensor = nullptr;
TfLiteTensor* outputTensor = nullptr;

int prevRSSI = 0;
bool hasPrevRSSI = false;
uint8_t targetChannel = 0; 

int scanTargetRSSI() {
  int n = WiFi.scanNetworks(false, false, false, 130, targetChannel);
  int foundRSSI = -999;
  for (int i = 0; i < n; i++) {
    if (WiFi.SSID(i) == TARGET_SSID) {
      foundRSSI = WiFi.RSSI(i);
      targetChannel = WiFi.channel(i);
      break;
    }
  }
  WiFi.scanDelete();
  return foundRSSI;
}

void setup() {
  Serial.begin(115200);
  delay(500);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  WiFi.mode(WIFI_STA);
  WiFi.disconnect(true);
  delay(100);

 
  tflModel = tflite::GetModel(motion_model);
  if (tflModel->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Model schema mismatch!");
    while (1) delay(1000);
  }

  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter static_interpreter(
      tflModel, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("AllocateTensors() failed!");
    while (1) delay(1000);
  }

  inputTensor = interpreter->input(0);
  outputTensor = interpreter->output(0);

  Serial.println("\n=== Wi-Fi RSSI TinyML Motion Detector Ready ===");
}

void loop() {
  if (!hasPrevRSSI) {
    int firstRSSI = scanTargetRSSI();
    if (firstRSSI == -999) {
      targetChannel = 0;
      Serial.println("Target Wi-Fi not found! Retrying...");
      delay(500);
      return;
    }
    prevRSSI = firstRSSI;
    hasPrevRSSI = true;
  }

  int changes[WINDOW_SIZE];
  int missCount = 0;

  // Collect 20 RSSI change samples via fast channel-locked scanning
  for (int i = 0; i < WINDOW_SIZE; i++) {
    int currentRSSI = scanTargetRSSI();
    if (currentRSSI == -999) {
      missCount++;
      if (missCount >= 10) {
        Serial.println("Target Wi-Fi lost! Retrying...");
        hasPrevRSSI = false;
        targetChannel = 0;
        return;
      }
      currentRSSI = prevRSSI; 
    } else {
      missCount = 0;
    }
    changes[i] = abs(currentRSSI - prevRSSI);
    prevRSSI = currentRSSI;
    delay(40);
  }

  float sumChanges = 0.0f;
  int maxChange = 0;
  int highCount = 0;
  int veryHighCount = 0;
  int burstCount = 0;

  for (int i = 0; i < WINDOW_SIZE; i++) {
    int c = changes[i];
    sumChanges += c;
    if (c > maxChange) maxChange = c;
    if (c > 3) highCount++;
    if (c > 5) veryHighCount++;
    if (i > 0 && changes[i] > 3 && changes[i - 1] > 3) {
      burstCount++;
    }
  }

  float rawFeatures[5] = {
    sumChanges / (float)WINDOW_SIZE,
    (float)maxChange,
    (float)highCount,
    (float)veryHighCount,
    (float)burstCount
  };

  for (int i = 0; i < 5; i++) {
    inputTensor->data.f[i] = (rawFeatures[i] - feature_mean[i]) / feature_std[i];
  }

  // Run TinyML inference
  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("Invoke failed!");
    return;
  }

  float score = outputTensor->data.f[0];
  bool isMotion = (score > 0.5f);

  digitalWrite(LED_PIN, isMotion ? HIGH : LOW);

  Serial.println("-----------------------------");
  Serial.printf("Avg Change : %.2f\n", rawFeatures[0]);
  Serial.printf("Max Change : %d\n", maxChange);
  Serial.printf("High (>3)  : %d\n", highCount);
  Serial.printf("VHigh (>5) : %d\n", veryHighCount);
  Serial.printf("Burst      : %d\n", burstCount);
  Serial.printf("AI Score   : %.3f\n", score);
  Serial.printf("Status     : %s\n", isMotion ? "MOTION" : "NO_MOTION");
}
