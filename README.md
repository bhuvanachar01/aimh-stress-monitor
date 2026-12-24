# AIMH Stress Monitor

**AIMH (AI on Mental Health)** is a prototype that estimates stress from two body signals: ECG and respiration. It has two parts:

- **Firmware** for an Arduino UNO R4 WiFi that reads an ADS1292R sensor and streams the signals over Wi-Fi.
- **A desktop trainer** in Python that turns recordings into heart-rate-variability and breathing features, then trains XGBoost models on them.

> This is a student prototype, not a medical device. Do not use it for diagnosis.

## How it works

```mermaid
flowchart LR
    S[ADS1292R sensor] -->|SPI| A[Arduino UNO R4 WiFi]
    A -->|JSON over TCP 7778| C[Companion app]
    C -->|stress state, TCP 7777| A
    W[WESAD recordings] --> T[Desktop trainer]
    T --> M[XGBoost models]
    M --> C
```

The companion app is not part of this repository.

## Repository layout

```
firmware/AIMH_UNO_R4_WIFI/   Arduino sketch
trainer/                     Flet desktop app for training
models/                      Trained XGBoost models and their metadata
data/                        Small synthetic sample
```

## Firmware

**Board:** Arduino UNO R4 WiFi

| ADS1292R | UNO R4 pin |
|---|---|
| CS | 10 |
| DRDY | 9 |
| PWDN / RESET | 8 |
| START | 7 |
| SPI | the board's hardware SPI pins |

1. Open `firmware/AIMH_UNO_R4_WIFI/AIMH_UNO_R4_WIFI.ino` in the Arduino IDE and upload it.
2. Open the Serial Monitor at 115200 baud and send your Wi-Fi details on one line:
   ```json
   {"wifi":{"ssid":"YourNetwork","password":"YourPassword"}}
   ```
3. The details are saved in EEPROM. Send `STATUS` to check them or `ERASE` to clear them.

The LED matrix shows `S` (searching), `OK` (connected), `ER` (error), or the stress level: `N`, `L`, `M`, `H`.

**Signal stream (port 7778),** nominally one JSON line every 200 ms:

```json
{"type":"signal","seq":12,"fs_ecg":250,"fs_rsp":25,"ts_start":48210,"ecg":[],"rsp":[]}
```

**Control channel (port 7777):** send `{"type":"state","stress":"HIGH"}` (or `MODERATE`, `LOW`) to update the LED matrix.

## Trainer

```bash
cd trainer
pip install -r requirements.txt
python main.py
```

The app reads `.pkl` files from the [WESAD dataset](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection), which you need to download separately. Only open `.pkl` files from a source you trust, because loading one can run code.

**Pipeline**

1. Resample ECG to 250 Hz and respiration to 25 Hz.
2. Band-pass filter ECG (0.5–40 Hz) and respiration (0.05–1 Hz).
3. Cut into 60-second windows with a 15-second step.
4. Extract five features: RMSSD, mean NN, SDNN, LF/HF ratio and respiration rate.
5. Train two XGBoost models: stress (binary) and emotion (neutral, amused, stressed).

Saving a new model keeps a timestamped backup of the old one. Those backups are ignored by Git.

## Known limitations

- **Validation is optimistic.** The trainer splits overlapping windows at random, so near-identical windows can land in both training and validation. A fair test would hold out whole participants.
- **Resuming needs an initial run first.** The calibration file is not included in `models/`, so train once before using "Resume Training".
