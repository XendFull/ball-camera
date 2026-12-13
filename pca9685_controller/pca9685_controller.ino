#include <Arduino.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <freertos/semphr.h>
#include <freertos/task.h>
#include "pca9685_mount.h"
#include "../ball_camera_wifi.h"

#if defined(ARDUINO_XIAO_ESP32S3) || defined(ARDUINO_XIAO_ESP32C3) || defined(ARDUINO_XIAO_ESP32C6)
constexpr int PCA_SCL_PIN = D1;
constexpr int PCA_SDA_PIN = D10;
#else
constexpr int PCA_SCL_PIN = 1;
constexpr int PCA_SDA_PIN = 10;
#endif
#if defined(CONFIG_IDF_TARGET_ESP32)
static_assert((PCA_SDA_PIN < 6 || PCA_SDA_PIN > 11) && (PCA_SCL_PIN < 6 || PCA_SCL_PIN > 11),
              "Classic ESP32 GPIO 6-11 are flash pins. Use a controller with usable pins 1 and 10, or set the I2C pins to match your wiring.");
#endif

constexpr uint8_t PAN_CHANNEL = 2;
constexpr uint8_t TILT_CHANNEL = 1;
constexpr uint8_t PCA_ADDRESS = 0x40;
constexpr int CENTER_US = 1500;
constexpr int PAN_MIN_US = 1000;
constexpr int PAN_MAX_US = 2000;
constexpr int TILT_MIN_US = 1200;
constexpr int TILT_MAX_US = 1800;
constexpr int DEADBAND = 80;
constexpr int NEAR_CENTER_OFFSET = 200;
constexpr int NEAR_CENTER_SPEED_US_PER_SECOND = 65;
constexpr int MAX_SPEED_US_PER_SECOND = 1000;
constexpr int ACCELERATION_US_PER_SECOND_SQUARED = 3400;
constexpr int BRAKING_US_PER_SECOND_SQUARED = 11000;
constexpr unsigned long MOTION_TIMEOUT_MS = 160;
constexpr int SERVO_PERIOD_MS = 20;
constexpr int PAN_MIN_TRACKING_SPEED_US_PER_SECOND = 32;
constexpr int TILT_MIN_TRACKING_SPEED_US_PER_SECOND = 24;
constexpr unsigned long PAN_IDLE_RELEASE_MS = 160;
constexpr unsigned long PAN_WAKE_CONFIRM_MS = 50;

struct AxisMotion {
  const int minUs;
  const int maxUs;
  const int minTrackingSpeed = 1;
  int positionMilliUs = CENTER_US * 1000;
  int pulseUs = CENTER_US;
  int speedUsPerSecond = 0;
};

Pca9685Mount servoDriver(Wire, PCA_ADDRESS);
AxisMotion panMotion{PAN_MIN_US, PAN_MAX_US, PAN_MIN_TRACKING_SPEED_US_PER_SECOND};
AxisMotion tiltMotion{TILT_MIN_US, TILT_MAX_US, TILT_MIN_TRACKING_SPEED_US_PER_SECOND};
bool panOutputEnabled = true;
unsigned long lastPanMovement = 0;
int panWakeDirection = 0;
unsigned long panWakeStarted = 0;
bool panWakeConfirmed = false;
int panOffset = 0;
int tiltOffset = 0;
unsigned long lastCommand = 0;
SemaphoreHandle_t servoLock = nullptr;
bool servoHealthy = true;

int desiredAxisSpeed(int offset, int minSpeed) {
  const int magnitude = abs(offset);
  if (magnitude <= DEADBAND) {
    return 0;
  }

  int speed;
  if (magnitude <= NEAR_CENTER_OFFSET) {
    speed = max(minSpeed, (magnitude - DEADBAND) * NEAR_CENTER_SPEED_US_PER_SECOND /
                       (NEAR_CENTER_OFFSET - DEADBAND));
  } else {
    speed = NEAR_CENTER_SPEED_US_PER_SECOND + (magnitude - NEAR_CENTER_OFFSET) *
        (MAX_SPEED_US_PER_SECOND - NEAR_CENTER_SPEED_US_PER_SECOND) / (1000 - NEAR_CENTER_OFFSET);
  }
  return offset < 0 ? -speed : speed;
}

int rampSpeed(int current, int desired) {
  // Brake to zero before moving in the opposite direction.
  const int target = current * desired < 0 ? 0 : desired;
  const int rate = abs(target) < abs(current) ? BRAKING_US_PER_SECOND_SQUARED
                                             : ACCELERATION_US_PER_SECOND_SQUARED;
  const int step = rate * SERVO_PERIOD_MS / 1000;
  return current + constrain(target - current, -step, step);
}

bool advanceAxis(uint8_t channel, AxisMotion &axis, int offset) {
  const int speed = rampSpeed(axis.speedUsPerSecond, desiredAxisSpeed(offset, axis.minTrackingSpeed));
  const int nextPosition = constrain(axis.positionMilliUs + speed * SERVO_PERIOD_MS,
                                     axis.minUs * 1000, axis.maxUs * 1000);
  const int nextPulse = (nextPosition + 500) / 1000;

  if (nextPulse != axis.pulseUs && !servoDriver.writeMicroseconds(channel, nextPulse)) {
    axis.speedUsPerSecond = 0;
    return false;
  }

  axis.speedUsPerSecond = nextPosition == axis.positionMilliUs ? 0 : speed;
  axis.positionMilliUs = nextPosition;
  axis.pulseUs = nextPulse;
  return true;
}

void confirmPanWake(int offset, unsigned long now) {
  if (panOutputEnabled) {
    return;
  }

  // Require fresh commands in the same direction, away from a reached travel limit.
  int direction = 0;
  if (offset > DEADBAND && panMotion.positionMilliUs < panMotion.maxUs * 1000) {
    direction = 1;
  } else if (offset < -DEADBAND && panMotion.positionMilliUs > panMotion.minUs * 1000) {
    direction = -1;
  }

  if (direction == 0 || direction != panWakeDirection ||
      now - lastCommand >= MOTION_TIMEOUT_MS) {
    panWakeDirection = direction;
    panWakeStarted = now;
    panWakeConfirmed = false;
  } else if (now - panWakeStarted >= PAN_WAKE_CONFIRM_MS) {
    panWakeConfirmed = true;
  }
}

bool updatePan(unsigned long now) {
  if (!panOutputEnabled) {
    if (!panWakeConfirmed) {
      return true;
    }
    if (!servoDriver.writeMicroseconds(PAN_CHANNEL, panMotion.pulseUs)) {
      return false;
    }
    panOutputEnabled = true;
    lastPanMovement = now;
    return true;
  }

  const int previousPosition = panMotion.positionMilliUs;
  if (!advanceAxis(PAN_CHANNEL, panMotion, panOffset)) {
    return false;
  }
  if (panMotion.positionMilliUs != previousPosition) {
    lastPanMovement = now;
  } else if (now - lastPanMovement >= PAN_IDLE_RELEASE_MS) {
    if (!servoDriver.disableOutput(PAN_CHANNEL)) {
      return false;
    }
    panOutputEnabled = false;
    panWakeDirection = 0;
    panWakeConfirmed = false;
  }
  return true;
}

void servoUpdateTask(void *) {
  TickType_t next = xTaskGetTickCount();
  while (true) {
    xSemaphoreTake(servoLock, portMAX_DELAY);
    const unsigned long now = millis();
    if (now - lastCommand >= MOTION_TIMEOUT_MS) {
      panOffset = 0;
      tiltOffset = 0;
      confirmPanWake(0, now);
    }
    const bool panOk = updatePan(now);
    const bool tiltOk = advanceAxis(TILT_CHANNEL, tiltMotion, tiltOffset);
    servoHealthy = panOk && tiltOk;
    xSemaphoreGive(servoLock);
    vTaskDelayUntil(&next, pdMS_TO_TICKS(SERVO_PERIOD_MS));
  }
}

constexpr size_t MAX_JPEG_BYTES = 65536;
constexpr unsigned long MAX_JPEG_AGE_MS = 140;
constexpr unsigned long CAMERA_ACTIVE_MS = 350;
constexpr unsigned long CAMERA_CAPTURE_INTERVAL_MS = 28;
uint8_t jpegBuffers[2][MAX_JPEG_BYTES];
SemaphoreHandle_t jpegLock = nullptr;
TaskHandle_t cameraCaptureWorker = nullptr;
uint8_t publishedBuffer = 0;
size_t publishedSize = 0;
unsigned long publishedAt = 0;
bool servoReady = false;

bool applyOffset(const char *body, size_t length) {
  int x = 0, y = 0, consumed = 0;
  if (!servoReady || sscanf(body, "%5d,%5d%n", &x, &y, &consumed) != 2 ||
      static_cast<size_t>(consumed) != length || x < -1000 || x > 1000 || y < -1000 || y > 1000) {
    return false;
  }

  xSemaphoreTake(servoLock, portMAX_DELAY);
  const unsigned long now = millis();
  confirmPanWake(x, now);
  panOffset = x;
  tiltOffset = y;
  lastCommand = now;
  const bool healthy = servoHealthy;
  xSemaphoreGive(servoLock);
  return healthy;
}

size_t getCameraJpeg(uint8_t *jpegBuffer) {
  static WiFiClient cameraClient;
  static HTTPClient cameraRequest;
  static bool ready = false;
  if (!ready) {
    const String url = String("http://") + VIDEO_IP.toString() + "/capture";
    ready = cameraRequest.begin(cameraClient, url);
    if (!ready) {
      return 0;
    }
    cameraRequest.setConnectTimeout(320);
    cameraRequest.setTimeout(420);
    cameraRequest.setReuse(true);
  }
  size_t received = 0;
  if (cameraRequest.GET() == HTTP_CODE_OK) {
    const int size = cameraRequest.getSize();
    if (size >= 4 && size <= static_cast<int>(MAX_JPEG_BYTES)) {
      auto *cameraStream = cameraRequest.getStreamPtr();
      if (cameraStream != nullptr) {
        received = cameraStream->readBytes(jpegBuffer, size);
        if (received != static_cast<size_t>(size)) {
          received = 0;
        }
      }
    }
  }
  if (received == 0) {
    cameraRequest.end();
    cameraClient.stop();
    ready = false;
  }
  return received;
}

void cameraCaptureTask(void *) {
  uint8_t captureBuffer = 1;
  bool previewActive = false;
  unsigned long lastPoll = 0;
  while (true) {
    if (ulTaskNotifyTake(pdTRUE, previewActive ? 0 : portMAX_DELAY) != 0) {
      previewActive = true;
      lastPoll = millis();
    }
    const unsigned long started = millis();
    if (started - lastPoll >= CAMERA_ACTIVE_MS) {
      previewActive = false;
      continue;
    }

    const size_t size = getCameraJpeg(jpegBuffers[captureBuffer]);
    if (size != 0) {
      xSemaphoreTake(jpegLock, portMAX_DELAY);
      const uint8_t previousBuffer = publishedBuffer;
      publishedBuffer = captureBuffer;
      publishedSize = size;
      publishedAt = millis();
      captureBuffer = previousBuffer;
      xSemaphoreGive(jpegLock);
    }

    const unsigned long elapsed = millis() - started;
    const unsigned long delayMs = elapsed < CAMERA_CAPTURE_INTERVAL_MS ?
                                  CAMERA_CAPTURE_INTERVAL_MS - elapsed : 1;
    vTaskDelay(max<TickType_t>(1, pdMS_TO_TICKS(delayMs)));
  }
}

bool writeUsb(const uint8_t *data, size_t count) {
  while (count != 0) {
    const size_t written = Serial.write(data, min(count, static_cast<size_t>(1024)));
    if (written == 0) {
      return false;
    }
    data += written;
    count -= written;
  }
  return true;
}

void sendCameraJpeg() {
  if (cameraCaptureWorker != nullptr) {
    xTaskNotifyGive(cameraCaptureWorker);
  }

  // Reply with the last complete frame while the camera task fetches the next one.
  const bool locked = jpegLock != nullptr && xSemaphoreTake(jpegLock, 0) == pdTRUE;
  uint32_t size = 0;
  if (locked) {
    if (millis() - publishedAt <= MAX_JPEG_AGE_MS) {
      size = publishedSize;
    }
    publishedSize = 0;
  }
  const uint8_t header[] = {'B', 'C', 'J', '1', static_cast<uint8_t>(size),
                            static_cast<uint8_t>(size >> 8), static_cast<uint8_t>(size >> 16),
                            static_cast<uint8_t>(size >> 24)};
  if (writeUsb(header, sizeof(header)) && size != 0) {
    writeUsb(jpegBuffers[publishedBuffer], size);
  }
  if (locked) {
    xSemaphoreGive(jpegLock);
  }
}

void setup() {
  Serial.begin(921600);
  WiFi.mode(WIFI_AP);
  if (WiFi.softAPConfig(CONTROLLER_IP, CONTROLLER_IP, CAMERA_SUBNET) &&
      WiFi.softAP(CAMERA_WIFI, CAMERA_PASSWORD, 6, false, 2)) {
    Serial.println("BallCamera Wi-Fi is available for the XIAO");
  } else {
    Serial.println("Could not start BallCamera Wi-Fi");
  }

  servoReady = Wire.begin(PCA_SDA_PIN, PCA_SCL_PIN, 100000) && servoDriver.begin() &&
               servoDriver.writeMicroseconds(PAN_CHANNEL, CENTER_US) &&
               servoDriver.writeMicroseconds(TILT_CHANNEL, CENTER_US);
  if (servoReady) {
    lastPanMovement = millis();
    servoLock = xSemaphoreCreateMutex();
    servoReady = servoLock != nullptr &&
                 xTaskCreate(servoUpdateTask, "camera-servos", 3072, nullptr, 2, nullptr) == pdPASS;
  }
  if (!servoReady) {
    Serial.printf("PCA9685 servo startup failed at 0x%02X. GPIO SDA %d, GPIO SCL %d.\n",
                  PCA_ADDRESS, PCA_SDA_PIN, PCA_SCL_PIN);
  }
  jpegLock = xSemaphoreCreateMutex();
  if (jpegLock == nullptr ||
      xTaskCreate(cameraCaptureTask, "camera-jpeg", 8192, nullptr, 1, &cameraCaptureWorker) != pdPASS) {
    cameraCaptureWorker = nullptr;
    Serial.println("Camera relay task could not start");
  }
  Serial.println("BALL_CAMERA_BRIDGE_V1");
}

void loop() {
  static char command[24];
  static size_t length = 0;
  static bool overflow = false;
  while (Serial.available()) {
    const int next = Serial.read();
    if (next == '\r') {
      continue;
    }
    if (next != '\n') {
      if (length < sizeof(command) - 1) {
        command[length++] = static_cast<char>(next);
      } else {
        overflow = true;
      }
      continue;
    }

    if (!overflow && length > 0) {
      command[length] = '\0';
      if (length == 1 && command[0] == '?') {
        Serial.println("BALL_CAMERA_BRIDGE_V1");
      } else if (length == 1 && command[0] == 'J') {
        sendCameraJpeg();
      } else if (command[0] == 'S') {
        Serial.println(applyOffset(command + 1, length - 1) ? "OK" : "ERR");
      }
    }
    length = 0;
    overflow = false;
  }
  delay(1);
}
