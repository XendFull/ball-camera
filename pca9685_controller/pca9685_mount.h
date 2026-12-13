#pragma once

#include <Arduino.h>
#include <Wire.h>

class Pca9685Mount {
 public:
  explicit Pca9685Mount(TwoWire &bus, uint8_t address = 0x40) : bus_(bus), address_(address) {}

  bool begin() {
    // Program the prescaler while the oscillator is asleep. 121 gives about 50 Hz.
    if (!writeRegister(0x00, 0x30) || !writeRegister(0xFE, 121) ||
        !writeRegister(0x01, 0x04) || !writeRegister(0x00, 0x20)) {
      return false;
    }
    delay(1);
    return writeRegister(0x00, 0xA0);
  }

  bool writeMicroseconds(uint8_t channel, unsigned microseconds) {
    if (channel >= 16 || microseconds >= 20000) {
      return false;
    }
    const unsigned ticks = (microseconds * 4096UL + 10000UL) / 20000UL;
    if (ticks >= 4096) {
      return false;
    }
    bus_.beginTransmission(address_);
    bus_.write(static_cast<uint8_t>(0x06 + 4 * channel));
    bus_.write(static_cast<uint8_t>(0));
    bus_.write(static_cast<uint8_t>(0));
    bus_.write(static_cast<uint8_t>(ticks & 0xFF));
    bus_.write(static_cast<uint8_t>(ticks >> 8));
    return bus_.endTransmission() == 0;
  }

  bool disableOutput(uint8_t channel) {
    // Set the channel's full-off bit. A later pulse write clears it.
    return channel < 16 && writeRegister(0x09 + 4 * channel, 0x10);
  }

 private:
  bool writeRegister(uint8_t reg, uint8_t value) {
    bus_.beginTransmission(address_);
    bus_.write(reg);
    bus_.write(value);
    return bus_.endTransmission() == 0;
  }

  TwoWire &bus_;
  uint8_t address_;
};
