#ifndef ADS1292R_H
#define ADS1292R_H
#include <Arduino.h>

class ADS1292R {
public:
  bool begin();
  void configureDefault(uint16_t fs_ecg);
  bool readSamples(int16_t *ecgOut, float *rspOut);
private:
  void writeReg(uint8_t addr, uint8_t val);
  uint8_t readReg(uint8_t addr);
  void sendCommand(uint8_t cmd);
};

#endif
