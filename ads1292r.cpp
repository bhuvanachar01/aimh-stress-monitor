#include "ads1292r.h"
#include <SPI.h>

// Adjust pins to your wiring
static const int PIN_CS    = 10; // SS
static const int PIN_DRDY  = 9;  // Data ready
static const int PIN_PWDN  = 8;
static const int PIN_START = 7;

// ADS1292R commands / registers (subset)
#define CMD_SDATAC  0x11
#define CMD_RDATAC  0x10

#define REG_CONFIG1 0x01
#define REG_CONFIG2 0x02
#define REG_CH1SET  0x04
#define REG_CH2SET  0x05

static SPISettings spiSet(1000000, MSBFIRST, SPI_MODE1);

bool ADS1292R::begin(){
  pinMode(PIN_CS, OUTPUT);   digitalWrite(PIN_CS, HIGH);
  pinMode(PIN_DRDY, INPUT);
  pinMode(PIN_PWDN, OUTPUT); digitalWrite(PIN_PWDN, HIGH);
  pinMode(PIN_START, OUTPUT);digitalWrite(PIN_START, LOW);

  delay(10);
  // Reset pulse
  digitalWrite(PIN_PWDN, LOW); delay(5);
  digitalWrite(PIN_PWDN, HIGH); delay(10);

  // Stop continuous-mode
  sendCommand(CMD_SDATAC);

  // Basic config defaults
  writeReg(REG_CONFIG1, 0x06); // DR ~ 500SPS (decimate in FW)
  writeReg(REG_CONFIG2, 0xB0); // internal test off, clk out off
  writeReg(REG_CH1SET,  0x10); // Normal electrode input
  writeReg(REG_CH2SET,  0x10); // Normal electrode input

  // Start conversions in read-data-continuous
  digitalWrite(PIN_START, HIGH);
  sendCommand(CMD_RDATAC);
  return true;
}

void ADS1292R::configureDefault(uint16_t /*fs_ecg*/){
  // Keep RDATAC ~500SPS, app/firmware decimates to ~250 Hz effective
  sendCommand(CMD_SDATAC);
  writeReg(REG_CONFIG1, 0x06);
  sendCommand(CMD_RDATAC);
}

bool ADS1292R::readSamples(int16_t *ecgOut, float *rspOut){
  if(digitalRead(PIN_DRDY)==HIGH) return false;

  // Read one frame: STATUS + CH1 + CH2 (3 bytes each) = 9 bytes
  uint8_t buf[9];
  SPI.beginTransaction(spiSet);
  digitalWrite(PIN_CS, LOW);
  for(int i=0;i<9;i++){ buf[i]=SPI.transfer(0x00); }
  digitalWrite(PIN_CS, HIGH);
  SPI.endTransaction();

  // 24-bit signed to 32-bit
  int32_t ch1 = (int32_t)((uint32_t)buf[3]<<16 | (uint32_t)buf[4]<<8 | buf[5]);
  if(ch1 & 0x800000) ch1 |= 0xFF000000;
  int32_t ch2 = (int32_t)((uint32_t)buf[6]<<16 | (uint32_t)buf[7]<<8 | buf[8]);
  if(ch2 & 0x800000) ch2 |= 0xFF000000;

  // Map to outputs: ECG int16 (scaled), RSP float normalized
  *ecgOut = (int16_t)(ch1 >> 8);          // downscale to int16
  *rspOut = (float)ch2 / 8388607.0f;      // ~[-1, 1]
  return true;
}

void ADS1292R::writeReg(uint8_t addr, uint8_t val){
  SPI.beginTransaction(spiSet);
  digitalWrite(PIN_CS, LOW);
  SPI.transfer(0x40 | (addr & 0x1F)); // WREG
  SPI.transfer(0x00);                 // 1 byte
  SPI.transfer(val);
  digitalWrite(PIN_CS, HIGH);
  SPI.endTransaction();
  delayMicroseconds(5);
}

uint8_t ADS1292R::readReg(uint8_t addr){
  SPI.beginTransaction(spiSet);
  digitalWrite(PIN_CS, LOW);
  SPI.transfer(0x20 | (addr & 0x1F)); // RREG
  SPI.transfer(0x00);
  uint8_t v = SPI.transfer(0x00);
  digitalWrite(PIN_CS, HIGH);
  SPI.endTransaction();
  return v;
}

void ADS1292R::sendCommand(uint8_t cmd){
  SPI.beginTransaction(spiSet);
  digitalWrite(PIN_CS, LOW);
  SPI.transfer(cmd);
  digitalWrite(PIN_CS, HIGH);
  SPI.endTransaction();
  delayMicroseconds(5);
}
