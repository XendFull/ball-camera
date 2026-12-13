#include <Arduino.h>
#include <WiFi.h>
#include <esp_camera.h>
#include <esp_http_server.h>
#include <esp_random.h>

// AI Thinker ESP32-CAM. GPIO 13 and 14 are available when the SD slot is idle.
constexpr int PAN_PIN = 13;
constexpr int TILT_PIN = 14;
constexpr int PAN_CHANNEL = 4;
constexpr int TILT_CHANNEL = 5;
constexpr int SERVO_HZ = 50;
constexpr int PWM_BITS = 14;
constexpr int CENTER_US = 1500;
constexpr int LOWER_US = 1200;
constexpr int UPPER_US = 1800;
constexpr int DEADBAND = 80;
constexpr int MAX_STEP_US = 16;
constexpr unsigned long MIN_COMMAND_INTERVAL_MS = 85;
constexpr unsigned long STREAM_INTERVAL_MS = 92;

int panPosition = CENTER_US;
int tiltPosition = CENTER_US;
unsigned long lastCommand = 0;
httpd_handle_t controlServer = nullptr;
httpd_handle_t videoServer = nullptr;

void writeServo(int channel, int microseconds) {
  const auto counts = (microseconds * ((1UL << PWM_BITS) - 1) + 10000) / 20000;
  ledcWriteChannel(channel, counts);
}

int followAxis(int position, int offset) {
  if (abs(offset) <= DEADBAND) {
    return position;
  }
  const int step = max(1, (abs(offset) - DEADBAND) * MAX_STEP_US / (1000 - DEADBAND));
  return constrain(position + (offset < 0 ? -step : step), LOWER_US, UPPER_US);
}

esp_err_t followHandler(httpd_req_t *request) {
  char body[24];
  const size_t length = request->content_len;
  if (length == 0 || length >= sizeof(body)) {
    return httpd_resp_send_err(request, HTTPD_400_BAD_REQUEST, "Expected x,y image offset");
  }
  size_t received = 0;
  while (received < length) {
    const int count = httpd_req_recv(request, body + received, length - received);
    if (count <= 0) {
      return ESP_FAIL;
    }
    received += count;
  }
  body[received] = '\0';

  int x = 0, y = 0, consumed = 0;
  if (sscanf(body, "%5d,%5d%n", &x, &y, &consumed) != 2 || static_cast<size_t>(consumed) != received ||
      x < -1000 || x > 1000 || y < -1000 || y > 1000) {
    return httpd_resp_send_err(request, HTTPD_400_BAD_REQUEST, "Offsets must be integers from -1000 to 1000");
  }

  const unsigned long now = millis();
  if (now - lastCommand >= MIN_COMMAND_INTERVAL_MS) {
    lastCommand = now;
    const int nextPan = followAxis(panPosition, x);
    const int nextTilt = followAxis(tiltPosition, y);
    if (nextPan != panPosition) {
      panPosition = nextPan;
      writeServo(PAN_CHANNEL, panPosition);
    }
    if (nextTilt != tiltPosition) {
      tiltPosition = nextTilt;
      writeServo(TILT_CHANNEL, tiltPosition);
    }
  }
  httpd_resp_set_status(request, "204 No Content");
  return httpd_resp_send(request, nullptr, 0);
}

esp_err_t streamHandler(httpd_req_t *request) {
  esp_err_t result = httpd_resp_set_type(request, "multipart/x-mixed-replace;boundary=frame");
  if (result != ESP_OK) {
    return result;
  }
  httpd_resp_set_hdr(request, "Cache-Control", "no-store");
  const char *boundary = "\r\n--frame\r\n";
  while (result == ESP_OK) {
    const unsigned long started = millis();
    camera_fb_t *frame = esp_camera_fb_get();
    if (frame == nullptr) {
      return ESP_FAIL;
    }
    char header[80];
    const int count = snprintf(header, sizeof(header), "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n",
                               static_cast<unsigned>(frame->len));
    result = httpd_resp_send_chunk(request, boundary, strlen(boundary));
    if (result == ESP_OK) {
      result = httpd_resp_send_chunk(request, header, count);
    }
    if (result == ESP_OK) {
      result = httpd_resp_send_chunk(request, reinterpret_cast<const char *>(frame->buf), frame->len);
    }
    esp_camera_fb_return(frame);
    const unsigned long elapsed = millis() - started;
    if (result == ESP_OK && elapsed < STREAM_INTERVAL_MS) {
      delay(STREAM_INTERVAL_MS - elapsed);
    }
  }
  return result;
}

bool startCamera() {
  // The camera uses a different LEDC timer from the servo PWM channels.
  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = 5;
  config.pin_d1 = 18;
  config.pin_d2 = 19;
  config.pin_d3 = 21;
  config.pin_d4 = 36;
  config.pin_d5 = 39;
  config.pin_d6 = 34;
  config.pin_d7 = 35;
  config.pin_xclk = 0;
  config.pin_pclk = 22;
  config.pin_vsync = 25;
  config.pin_href = 23;
  config.pin_sccb_sda = 26;
  config.pin_sccb_scl = 27;
  config.pin_pwdn = 32;
  config.pin_reset = -1;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  const bool extraMemory = psramFound();
  config.frame_size = extraMemory ? FRAMESIZE_VGA : FRAMESIZE_QVGA;
  config.jpeg_quality = extraMemory ? 12 : 16;
  config.fb_count = extraMemory ? 2 : 1;
  config.fb_location = extraMemory ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
  config.grab_mode = extraMemory ? CAMERA_GRAB_LATEST : CAMERA_GRAB_WHEN_EMPTY;
  const esp_err_t result = esp_camera_init(&config);
  if (result != ESP_OK) {
    Serial.printf("Camera setup failed: 0x%x\n", result);
  }
  return result == ESP_OK;
}

void setup() {
  Serial.begin(115200);
  if (!startCamera()) {
    return;
  }
  if (!ledcAttachChannel(PAN_PIN, SERVO_HZ, PWM_BITS, PAN_CHANNEL) ||
      !ledcAttachChannel(TILT_PIN, SERVO_HZ, PWM_BITS, TILT_CHANNEL)) {
    Serial.println("Could not start camera mount PWM");
    return;
  }
  writeServo(PAN_CHANNEL, CENTER_US);
  writeServo(TILT_CHANNEL, CENTER_US);

  WiFi.mode(WIFI_AP);
  char password[17];
  snprintf(password, sizeof(password), "%08lx%08lx", static_cast<unsigned long>(esp_random()),
           static_cast<unsigned long>(esp_random()));
  if (!WiFi.softAP("BallCamera", password, 6, false, 1)) {
    Serial.println("Could not start camera Wi-Fi");
    return;
  }

  httpd_config_t controlConfig = HTTPD_DEFAULT_CONFIG();
  controlConfig.recv_wait_timeout = 1;
  httpd_config_t videoConfig = HTTPD_DEFAULT_CONFIG();
  videoConfig.server_port = 81;
  videoConfig.ctrl_port = controlConfig.ctrl_port + 1;
  videoConfig.send_wait_timeout = 2;
  httpd_uri_t followRoute = {};
  followRoute.uri = "/follow";
  followRoute.method = HTTP_POST;
  followRoute.handler = followHandler;
  httpd_uri_t videoRoute = {};
  videoRoute.uri = "/stream";
  videoRoute.method = HTTP_GET;
  videoRoute.handler = streamHandler;

  if (httpd_start(&controlServer, &controlConfig) != ESP_OK ||
      httpd_register_uri_handler(controlServer, &followRoute) != ESP_OK ||
      httpd_start(&videoServer, &videoConfig) != ESP_OK ||
      httpd_register_uri_handler(videoServer, &videoRoute) != ESP_OK) {
    if (controlServer != nullptr) httpd_stop(controlServer);
    if (videoServer != nullptr) httpd_stop(videoServer);
    Serial.println("Could not start camera servers");
    return;
  }
  Serial.printf("Join BallCamera with password %s\n", password);
  Serial.print("Camera address: ");
  Serial.println(WiFi.softAPIP());
}

void loop() {
  delay(1000);
}
