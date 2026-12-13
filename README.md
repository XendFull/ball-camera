# Ball Camera

The laptop plugs into the servo ESP32 over **USB-C**. That ESP32 creates **BallCamera** Wi-Fi. The XIAO camera joins it and sends individual JPEG frames to the ESP32, which relays them over USB to the laptop.

## Wiring on the servo ESP32

| PCA9685 connection | Connect to |
| --- | --- |
| SCL | Pin 1 |
| SDA | Pin 10 |
| VCC | ESP32 3.3 V |
| GND | ESP32 ground and servo supply ground |
| V+ | Separate regulated 5 V servo supply |
| Channel 2 | Pan servo |
| Channel 1 | Tilt servo |

The PCA9685 address is `0x40`. The sketch uses the printed D1 and D10 labels on XIAO controllers and GPIO 1 and GPIO 10 on a generic ESP32-S3 controller.

## First-time setup

Copy `ball_camera_wifi.example.h` to `ball_camera_wifi.h` and set your own Wi-Fi password of at least eight characters. Both sketches use this local header.

Install dependencies with `python -m pip install -r requirements.txt`. The preview loads the included `ball.pt` model. Use the alignment keys below to calibrate your mount.

## USB setup

1. Upload `pca9685_controller/pca9685_controller.ino` to the ESP32 connected to the PCA9685. For an native USB connection on the ESP32-C3 or ESP32-S3, enable **USB CDC On Boot**. Use the UART Serial setting if your USB connector uses a USB-to-UART bridge.
2. Power the XIAO camera. It uses `wifi_camera/wifi_camera.ino` with the `/capture` endpoint and joins BallCamera over Wi-Fi.
3. Plug the servo ESP32 into the laptop with a USB data cable. Close Arduino Serial Monitor so Python can use the COM port.
4. Run `camera_mount.py` in VS Code. If discovery needs a port number, use `python .\camera_mount.py --port COM5` with your controller's COM number.
5. Show the black ball and press **F** to follow. Use **R** to reverse both axes, **H** for pan, and **V** for tilt.

With an earlier Wi-Fi controller sketch, use `python .\camera_mount.py --wifi` and connect the laptop to BallCamera. The local webcam demo is `tabletop.py`.
