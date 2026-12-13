#include <Arduino.h>
#include <WiFi.h>
#include <esp_camera.h>
#include <esp_http_server.h>
#include "../ball_camera_wifi.h"

constexpr unsigned long STREAM_INTERVAL_MS = 92;
constexpr size_t MAX_RELAY_JPEG_BYTES = 65536;
constexpr int MAX_RELAY_JPEG_COMPRESSION = 55;
httpd_handle_t videoServer = nullptr;
httpd_handle_t snapshotServer = nullptr;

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

camera_fb_t *captureRelayFrame() {
  for (int attempt = 0; attempt < 2; ++attempt) {
    camera_fb_t *frame = esp_camera_fb_get();
    if (frame == nullptr || frame->len <= MAX_RELAY_JPEG_BYTES) {
      return frame;
    }
    esp_camera_fb_return(frame);

    // Keep busy scenes within the USB relay's frame buffer.
    sensor_t *sensor = esp_camera_sensor_get();
    if (sensor == nullptr || sensor->status.quality >= MAX_RELAY_JPEG_COMPRESSION) {
      break;
    }
    const int quality = min(static_cast<int>(sensor->status.quality) + 8,
                            MAX_RELAY_JPEG_COMPRESSION);
    if (sensor->set_quality(sensor, quality) != 0) {
      break;
    }
  }
  return nullptr;
}

esp_err_t snapshotHandler(httpd_req_t *request) {
  camera_fb_t *frame = captureRelayFrame();
  if (frame == nullptr) {
    return httpd_resp_send_err(request, HTTPD_500_INTERNAL_SERVER_ERROR, "Camera frame unavailable");
  }
  httpd_resp_set_type(request, "image/jpeg");
  httpd_resp_set_hdr(request, "Cache-Control", "no-store");
  const esp_err_t result = httpd_resp_send(request, reinterpret_cast<const char *>(frame->buf), frame->len);
  esp_camera_fb_return(frame);
  return result;
}

bool startCamera() {
  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
#if defined(ARDUINO_XIAO_ESP32S3)
  config.pin_d0 = 15;
  config.pin_d1 = 17;
  config.pin_d2 = 18;
  config.pin_d3 = 16;
  config.pin_d4 = 14;
  config.pin_d5 = 12;
  config.pin_d6 = 11;
  config.pin_d7 = 48;
  config.pin_xclk = 10;
  config.pin_pclk = 13;
  config.pin_vsync = 38;
  config.pin_href = 47;
  config.pin_sccb_sda = 40;
  config.pin_sccb_scl = 39;
  config.pin_pwdn = -1;
  config.pin_reset = -1;
#elif defined(CONFIG_IDF_TARGET_ESP32)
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
#else
#error Select XIAO_ESP32S3 or AI Thinker ESP32-CAM for the camera board.
#endif
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  const bool extraMemory = psramFound();
  config.frame_size = FRAMESIZE_QVGA;
  config.jpeg_quality = 17;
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
  WiFi.mode(WIFI_STA);
  if (!WiFi.config(VIDEO_IP, CONTROLLER_IP, CAMERA_SUBNET)) {
    Serial.println("Could not set the video board IP");
    return;
  }
  WiFi.setAutoReconnect(true);
  WiFi.setSleep(false);
  WiFi.begin(CAMERA_WIFI, CAMERA_PASSWORD);
  httpd_config_t snapshotConfig = HTTPD_DEFAULT_CONFIG();
  snapshotConfig.send_wait_timeout = 2;
  httpd_uri_t snapshotRoute = {};
  snapshotRoute.uri = "/capture";
  snapshotRoute.method = HTTP_GET;
  snapshotRoute.handler = snapshotHandler;
  if (httpd_start(&snapshotServer, &snapshotConfig) != ESP_OK ||
      httpd_register_uri_handler(snapshotServer, &snapshotRoute) != ESP_OK) {
    if (snapshotServer != nullptr) {
      httpd_stop(snapshotServer);
    }
    Serial.println("Could not start JPEG capture");
  }

  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 81;
  config.ctrl_port = snapshotConfig.ctrl_port + 1;
  config.send_wait_timeout = 2;
  httpd_uri_t route = {};
  route.uri = "/stream";
  route.method = HTTP_GET;
  route.handler = streamHandler;
  if (httpd_start(&videoServer, &config) != ESP_OK || httpd_register_uri_handler(videoServer, &route) != ESP_OK) {
    if (videoServer != nullptr) {
      httpd_stop(videoServer);
    }
    Serial.println("Could not start the video server");
    return;
  }
  Serial.printf("Joining %s. Video will be at http://%s:81/stream\n",
                CAMERA_WIFI, VIDEO_IP.toString().c_str());
}

void loop() {
  static bool wasConnected = false;
  const bool connected = WiFi.status() == WL_CONNECTED;
  if (connected && !wasConnected) {
    Serial.printf("Video ready at http://%s:81/stream\n", WiFi.localIP().toString().c_str());
  }
  wasConnected = connected;
  delay(250);
}
