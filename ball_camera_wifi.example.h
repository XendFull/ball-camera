#pragma once

#include <WiFi.h>

constexpr char CAMERA_WIFI[] = "BallCamera";
constexpr char CAMERA_PASSWORD[] = "replace-this-password";
const IPAddress CONTROLLER_IP(192, 168, 4, 1);
const IPAddress VIDEO_IP(192, 168, 4, 200);
const IPAddress CAMERA_SUBNET(255, 255, 255, 0);
