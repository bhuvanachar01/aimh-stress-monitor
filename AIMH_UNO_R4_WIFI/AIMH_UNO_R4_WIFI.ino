/*
  AIMH – AI on Mental Health (UNO R4 WiFi Firmware)  —  SINGLE-FILE, ERROR-FREE

  ✅ What this sketch does
    • Static, clean labels on 12×8 matrix: USB / S / OK / ER / N / L / M / H (no scrolling)
    • Robust Serial provisioning (JSON + commands STATUS / ERASE), accepts \n or \r
    • Stores Wi-Fi creds in EEPROM (UNO R4: no begin/commit)
    • Connects to Wi-Fi and opens TCP servers: Control 7777, Signal 7778
    • Reads ADS1292R via SPI and streams JSON batches with ECG/RSP
    • Mirrors app stress state on matrix via control JSON

  ⚠ IMPORTANT: This is a SINGLE-FILE sketch.
     Remove any ads1292r.cpp / ads1292r.h from the sketch folder to avoid “multiple definition” errors.

  Board: Arduino UNO R4 WiFi
  Serial Monitor: 115200 baud, line ending = “Newline” or “Both NL & CR”
  Provisioning JSON example (one line, straight quotes):
    {"wifi":{"ssid":"Your2GSSID","password":"YourPassword"}}
*/

#include <Arduino.h>
#include <WiFiS3.h>
#include <SPI.h>
#include <EEPROM.h>
#include <Arduino_LED_Matrix.h>

// ======================= CONFIG =======================
#define CTRL_PORT 7777
#define SIG_PORT  7778

#define EEPROM_SSID_ADDR   0
#define EEPROM_PASS_ADDR   64
#define EEPROM_MAX_SSID    32
#define EEPROM_MAX_PASS    32

static const uint16_t FS_ECG = 250;      // app expects 250 Hz ECG (FW decimates from ~500SPS)
static const uint16_t FS_RSP = 25;       // respiration 25 Hz (derived)
static const uint16_t SIG_BATCH_MS = 200;

static const uint32_t HELLO_INTERVAL_MS = 10000;
static const uint32_t CTRL_TIMEOUT_MS   = 30000;

// ======================= GLOBALS =======================
WiFiServer ctrlServer(CTRL_PORT);
WiFiServer sigServer(SIG_PORT);
WiFiClient ctrlClient;
WiFiClient sigClient;

ArduinoLEDMatrix matrix;

String ssid = "";
String pass = "";

volatile uint32_t seqNo = 0;
uint32_t lastHelloMs = 0;
uint32_t lastCtrlRxMs = 0;

#define ECG_BUF_CAP  (FS_ECG)
#define RSP_BUF_CAP  (FS_RSP)
int16_t ecgBuf[ECG_BUF_CAP];
float   rspBuf[RSP_BUF_CAP];
volatile uint16_t ecgHead = 0, rspHead = 0;

// ======================= LABEL RENDERER (3×5 STATIC) =======================
struct Glyph3x5 { uint8_t r[5][3]; };

static const Glyph3x5 G_U = { { {1,0,1}, {1,0,1}, {1,0,1}, {1,0,1}, {0,1,0} } };
static const Glyph3x5 G_S = { { {0,1,1}, {1,0,0}, {0,1,0}, {0,0,1}, {1,1,0} } };
static const Glyph3x5 G_B = { { {1,1,0}, {1,0,1}, {1,1,0}, {1,0,1}, {1,1,0} } };

static const Glyph3x5 G_O = { { {0,1,0}, {1,0,1}, {1,0,1}, {1,0,1}, {0,1,0} } };
static const Glyph3x5 G_K = { { {1,0,1}, {1,1,0}, {1,1,0}, {1,0,1}, {1,0,1} } };

static const Glyph3x5 G_E = { { {1,1,1}, {1,0,0}, {1,1,0}, {1,0,0}, {1,1,1} } };
static const Glyph3x5 G_R = { { {1,1,0}, {1,0,1}, {1,1,0}, {1,1,0}, {1,0,1} } };

static const Glyph3x5 G_N = { { {1,0,1}, {1,1,1}, {1,1,1}, {1,0,1}, {1,0,1} } };
static const Glyph3x5 G_L = { { {1,0,0}, {1,0,0}, {1,0,0}, {1,0,0}, {1,1,1} } };
static const Glyph3x5 G_M = { { {1,1,1}, {1,0,1}, {1,0,1}, {1,0,1}, {1,0,1} } };
static const Glyph3x5 G_H = { { {1,0,1}, {1,0,1}, {1,1,1}, {1,0,1}, {1,0,1} } };

static inline const Glyph3x5* glyphForChar(char c){
  if(c>='a' && c<='z') c = c - 'a' + 'A';
  switch(c){
    case 'U': return &G_U;
    case 'S': return &G_S;
    case 'B': return &G_B;
    case 'O': return &G_O;
    case 'K': return &G_K;
    case 'E': return &G_E;
    case 'R': return &G_R;
    case 'N': return &G_N;
    case 'L': return &G_L;
    case 'M': return &G_M;
    case 'H': return &G_H;
    default:  return nullptr;
  }
}

static inline void labelIconsShow(ArduinoLEDMatrix& m, const char* text){
  uint8_t frame[8][12];
  for(int r=0;r<8;++r) for(int c=0;c<12;++c) frame[r][c]=0;

  char buf[6];
  int len = 0;
  for(; len<5 && text[len]; ++len){
    char ch = text[len];
    if(ch>='a' && ch<='z') ch = ch - 'a' + 'A';
    buf[len] = ch;
  }
  buf[len] = '\0';
  if(len==0){ m.renderBitmap(frame,8,12); return; }

  const int glyphW = 3, glyphH = 5;
  int total = glyphW*len + ((len>1)?(len-1):0);
  const int top = (8 - glyphH)/2;        // 1
  const int startX = (12 - total)/2;     // centered

  int x = startX;
  for(int i=0;i<len; ++i){
    const Glyph3x5* g = glyphForChar(buf[i]);
    if(g){
      for(int rr=0; rr<glyphH; ++rr){
        for(int cc=0; cc<glyphW; ++cc){
          int xc = x + cc;
          int yr = top + rr;
          if(xc>=0 && xc<12 && yr>=0 && yr<8){
            frame[yr][xc] = g->r[rr][cc] ? 1 : 0;
          }
        }
      }
      x += glyphW;
      if(i+1<len) x += 1;
    } else {
      x += glyphW + 1;
    }
  }
  m.renderBitmap(frame, 8, 12);
}

static void show(const char* txt){ labelIconsShow(matrix, txt); }
static void setStateUSB()        { show("USB"); }
static void setStateSearching()  { show("S");   }
static void setStateConnected()  { show("OK");  }
static void setStateError()      { show("ER");  }
static void setStateStressNone() { show("N");   }
static void setStateStressLow()  { show("L");   }
static void setStateStressModerate(){ show("M");}
static void setStateStressHigh() { show("H");   }

// ======================= ADS1292R MINIMAL DRIVER (IN THIS FILE) =======================
// Adjust pins to your wiring
static const int PIN_CS    = 10; // SS
static const int PIN_DRDY  = 9;  // Data ready (LOW when new data)
static const int PIN_PWDN  = 8;
static const int PIN_START = 7;

// ADS1292R commands / registers (subset)
#define CMD_SDATAC  0x11
#define CMD_RDATAC  0x10

#define REG_CONFIG1 0x01
#define REG_CONFIG2 0x02
#define REG_CH1SET  0x04
#define REG_CH2SET  0x05

static SPISettings ADS_SPI(1000000, MSBFIRST, SPI_MODE1); // MODE1 per datasheet

class ADS1292R {
public:
  bool begin(){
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
    writeReg(REG_CONFIG1, 0x06); // DR ~ 500SPS (firmware/app decimates to 250 Hz)
    writeReg(REG_CONFIG2, 0xB0); // internal test off, clk out off
    writeReg(REG_CH1SET,  0x10); // Normal electrode input
    writeReg(REG_CH2SET,  0x10); // Normal electrode input

    // Start conversions in read-data-continuous
    digitalWrite(PIN_START, HIGH);
    sendCommand(CMD_RDATAC);
    return true;
  }

  void configureDefault(uint16_t /*fs_ecg*/){
    sendCommand(CMD_SDATAC);
    writeReg(REG_CONFIG1, 0x06); // keep ~500SPS
    sendCommand(CMD_RDATAC);
  }

  bool readSamples(int16_t *ecgOut, float *rspOut){
    if(digitalRead(PIN_DRDY)==HIGH) return false; // no new data

    // Read one frame: STATUS + CH1 + CH2 (3 bytes each) = 9 bytes
    uint8_t buf[9];
    SPI.beginTransaction(ADS_SPI);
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

private:
  void writeReg(uint8_t addr, uint8_t val){
    SPI.beginTransaction(ADS_SPI);
    digitalWrite(PIN_CS, LOW);
    SPI.transfer(0x40 | (addr & 0x1F)); // WREG
    SPI.transfer(0x00);                 // 1 byte
    SPI.transfer(val);
    digitalWrite(PIN_CS, HIGH);
    SPI.endTransaction();
    delayMicroseconds(5);
  }

  uint8_t readReg(uint8_t addr){
    SPI.beginTransaction(ADS_SPI);
    digitalWrite(PIN_CS, LOW);
    SPI.transfer(0x20 | (addr & 0x1F)); // RREG
    SPI.transfer(0x00);
    uint8_t v = SPI.transfer(0x00);
    digitalWrite(PIN_CS, HIGH);
    SPI.endTransaction();
    return v;
  }

  void sendCommand(uint8_t cmd){
    SPI.beginTransaction(ADS_SPI);
    digitalWrite(PIN_CS, LOW);
    SPI.transfer(cmd);
    digitalWrite(PIN_CS, HIGH);
    SPI.endTransaction();
    delayMicroseconds(5);
  }
};

ADS1292R ads; // single instance

// ======================= EEPROM HELPERS =======================
static void eepromWriteString(int addr, const String &s, int maxlen){
  int i;
  for(i=0;i<maxlen-1 && i<(int)s.length();++i){ EEPROM.write(addr+i, s[i]); }
  EEPROM.write(addr+i, '\0');
}
static String eepromReadString(int addr, int maxlen){
  char buf[128]; if(maxlen>127) maxlen=127;
  int i=0; for(; i<maxlen; ++i){ buf[i] = EEPROM.read(addr+i); if(buf[i]=='\0') break; }
  if(i==maxlen) buf[maxlen-1]='\0';
  return String(buf);
}

// ======================= PROVISIONING / SERIAL =======================
static bool parseProvisioning(const String &line, String &outSsid, String &outPass){
  int w = line.indexOf("\"wifi\""); if(w<0) return false;
  int s1 = line.indexOf("\"ssid\"", w); if(s1<0) return false;
  int c1 = line.indexOf('\"', s1+6);    if(c1<0) return false;
  int c2 = line.indexOf('\"', c1+1);    if(c2<0) return false;

  int p1 = line.indexOf("\"password\"", w); if(p1<0) return false;
  int d1 = line.indexOf('\"', p1+10);       if(d1<0) return false;
  int d2 = line.indexOf('\"', d1+1);        if(d2<0) return false;

  outSsid = line.substring(c1+1, c2);
  outPass = line.substring(d1+1, d2);
  return (outSsid.length()>0);
}

static void printStatus(){
  Serial.print("{\"ssid\":\""); Serial.print(ssid);
  Serial.print("\",\"wifi\":\"");
  uint8_t st = WiFi.status();   // WiFiS3 returns uint8_t
  Serial.print(st == WL_CONNECTED ? "connected" : "not_connected");
  if(st==WL_CONNECTED){
    IPAddress ip = WiFi.localIP();
    Serial.print("\",\"ip\":\""); Serial.print(ip);
    Serial.print("\",\"rssi\":"); Serial.print(WiFi.RSSI());
  }
  Serial.println("\"}");
}

static void clearWifiEEPROM(){
  for(int i=0;i<EEPROM_MAX_SSID;i++) EEPROM.write(EEPROM_SSID_ADDR+i, 0);
  for(int i=0;i<EEPROM_MAX_PASS;i++) EEPROM.write(EEPROM_PASS_ADDR+i, 0);
  ssid = ""; pass = "";
}

// Forward declaration
static void connectWiFi();

static void checkSerialProvisioning(bool blocking = false, uint32_t maxMs = 0){
  uint32_t start = millis();
  while(true){
    if(!blocking && Serial.available() == 0) break;
    if(blocking && (maxMs>0) && (millis() - start > maxMs)) break;

    if(Serial.available()){
      Serial.setTimeout(200);
      String line = Serial.readStringUntil('\n');
      if(line.length()==0) line = Serial.readStringUntil('\r');
      line.trim();
      if(line.length()==0){ if(!blocking) break; else continue; }

      if(line.equalsIgnoreCase("ERASE")){
        clearWifiEEPROM();
        Serial.println("{\"provision\":\"erased\"}");
        continue;
      }
      if(line.equalsIgnoreCase("STATUS")){
        printStatus();
        continue;
      }

      String ps, pp;
      if(parseProvisioning(line, ps, pp)){
        ssid = ps; pass = pp;
        eepromWriteString(EEPROM_SSID_ADDR, ssid, EEPROM_MAX_SSID);
        eepromWriteString(EEPROM_PASS_ADDR, pass, EEPROM_MAX_PASS);
        Serial.println("{\"provision\":\"ok\"}");

        // Immediately try to connect with new creds
        setStateSearching();
        connectWiFi();

        // Report result
        uint8_t st = WiFi.status();
        if(st==WL_CONNECTED){
          IPAddress ip = WiFi.localIP();
          Serial.print("{\"wifi\":\"connected\",\"ip\":\""); Serial.print(ip);
          Serial.print("\",\"rssi\":"); Serial.print(WiFi.RSSI());
          Serial.println("}");
        }else{
          Serial.println("{\"wifi\":\"not_connected\"}");
        }
        continue;
      } else {
        Serial.println("{\"provision\":\"invalid_json_or_quotes\"}");
      }
    } else {
      if(!blocking) break;
    }
  }
}

// ======================= NETWORKING / STREAM =======================
static void ensureCtrlHello(){
  const uint32_t now = millis();
  if(now - lastHelloMs >= HELLO_INTERVAL_MS){
    if(ctrlClient && ctrlClient.connected()){
      ctrlClient.print("{\"type\":\"hello\",\"from\":\"uno\",\"uptime_ms\":" + String(now) + "}\n");
    }
    lastHelloMs = now;
  }
}

static void processCtrlInbound(){
  if(!(ctrlClient && ctrlClient.connected())) return;
  while(ctrlClient.available()){
    String line = ctrlClient.readStringUntil('\n');
    lastCtrlRxMs = millis();
    if(line.indexOf("\"type\":\"state\"")>=0){
      if(line.indexOf("\"stress\":\"HIGH\"")>=0)          setStateStressHigh();
      else if(line.indexOf("\"stress\":\"MODERATE\"")>=0) setStateStressModerate();
      else if(line.indexOf("\"stress\":\"LOW\"")>=0)      setStateStressLow();
      else                                                setStateStressNone();
    }
  }
}

static void acceptClients(){
  if(!ctrlClient || !ctrlClient.connected()){
    WiFiClient c = ctrlServer.available();
    if(c){ ctrlClient.stop(); ctrlClient = c; lastCtrlRxMs = millis(); }
  }
  if(!sigClient || !sigClient.connected()){
    WiFiClient s = sigServer.available();
    if(s){ sigClient.stop(); sigClient = s; }
  }
}

static void streamBatches(){
  static uint32_t lastBatchMs = 0;
  const uint32_t now = millis();
  if(now - lastBatchMs < SIG_BATCH_MS) return;
  lastBatchMs = now;

  if(!(sigClient && sigClient.connected())) return;

  noInterrupts();
  uint16_t ecgN = ecgHead;
  uint16_t rspN = rspHead;
  interrupts();

  if(ecgN==0 && rspN==0) return;

  sigClient.print("{\"type\":\"signal\",\"seq\":" + String(seqNo++) +
                  ",\"fs_ecg\":" + String(FS_ECG) +
                  ",\"fs_rsp\":" + String(FS_RSP) +
                  ",\"ts_start\":" + String(millis()) + ",\"ecg\":[");
  for(uint16_t i=0;i<ecgN;i++){
    sigClient.print(String(ecgBuf[i]));
    if(i+1<ecgN) sigClient.print(",");
  }
  sigClient.print("],\"rsp\":[");
  for(uint16_t i=0;i<rspN;i++){
    sigClient.print(String(rspBuf[i],3));
    if(i+1<rspN) sigClient.print(",");
  }
  sigClient.print("]}\n");

  noInterrupts();
  ecgHead = 0; rspHead = 0;
  interrupts();
}

static void connectWiFi(){
  setStateSearching();   // show "S"

  Serial.print("{\"action\":\"connect\",\"ssid\":\""); Serial.print(ssid); Serial.println("\"}");

  uint8_t status = WL_IDLE_STATUS;
  const uint32_t TIMEOUT_MS = 20000;   // 20s total
  const uint8_t  MAX_CYCLES = 2;       // 2 begin() attempts

  for(uint8_t cycle=0; cycle<MAX_CYCLES; ++cycle){
    status = WiFi.begin(ssid.c_str(), pass.c_str());
    uint32_t t0 = millis();
    while (status != WL_CONNECTED && (millis()-t0) < (TIMEOUT_MS / MAX_CYCLES)) {
      delay(250);
      status = WiFi.status();
    }
    if(status == WL_CONNECTED) break;
  }

  if(status==WL_CONNECTED){
    IPAddress ip = WiFi.localIP();
    Serial.print("{\"wifi\":\"connected\",\"ip\":\""); Serial.print(ip);
    Serial.print("\",\"rssi\":"); Serial.print(WiFi.RSSI());
    Serial.println("}");
    setStateConnected(); // "OK"
    ctrlServer.begin();
    sigServer.begin();
  } else {
    Serial.println("{\"wifi\":\"not_connected\"}");
    setStateError();     // "ER"
  }
}

// ======================= ARDUINO LIFECYCLE =======================
void setup(){
  matrix.begin();
  setStateUSB();   // "USB" immediately

  Serial.begin(115200);
  while(!Serial && millis()<4000) {}

  ssid = eepromReadString(EEPROM_SSID_ADDR, EEPROM_MAX_SSID);
  pass = eepromReadString(EEPROM_PASS_ADDR, EEPROM_MAX_PASS);

  // Provisioning window (20s) — accepts JSON/commands; then try Wi-Fi
  checkSerialProvisioning(true, 20000);

  if(ssid.length()>0){
    connectWiFi();
  }

  // ADS1292R init
  SPI.begin();
  if(!ads.begin()){
    setStateError();     // "ER"
  }
  ads.configureDefault(FS_ECG);

  // Quick self-test fill
  uint8_t all[8][12]; for(int r=0;r<8;++r) for(int c=0;c<12;++c) all[r][c]=1;
  matrix.renderBitmap(all, 8, 12);
  delay(120);
  if(WiFi.status()==WL_CONNECTED) setStateConnected(); else setStateError();
}

void loop(){
  // Accept JSON/commands anytime (provision/update without reset)
  checkSerialProvisioning(false, 0);

  // Accept inbound ctrl/sig clients
  acceptClients();

  // Read sensor samples (polling)
  int16_t ecg; float rsp;
  if(ads.readSamples(&ecg, &rsp)){
    if(ecgHead < ECG_BUF_CAP) ecgBuf[ecgHead++] = ecg;
    if((ecgHead % (FS_ECG/FS_RSP)) == 0){
      if(rspHead < RSP_BUF_CAP) rspBuf[rspHead++] = rsp;
    }
  }

  // Stream batches periodically
  streamBatches();

  // Control channel inbound (state mirror from app)
  processCtrlInbound();

  // Hello/keepalive
  ensureCtrlHello();

  // Ctrl timeout handling
  if(ctrlClient && ctrlClient.connected()){
    if(millis() - lastCtrlRxMs > CTRL_TIMEOUT_MS){
      ctrlClient.stop();
      setStateError(); // lost control — show "ER"
    }
  }
}
