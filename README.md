# Real-Time Indoor Human Motion Recognition on TI AWR1843BOOST (Fedora Linux)

Python implementation of *"Indoor Human Motion Recognition Based on FMCW Radar and Threshold Comparison Algorithm"* (He et al., IEEE Access, 2025), adapted from 60.5 GHz (BGT60TR13C) to the **77–81 GHz Texas Instruments AWR1843BOOST** TDM-MIMO radar on **Fedora Linux**.

## Features
- **Virtual Array Translation (`TX1, TX2` TDM + `RX1..RX4`):**
  - `Virtual_Rx0 = (TX1, RX1)`, `Virtual_Rx1 = (TX1, RX2)` ($\lambda/2$ horizontal), `Virtual_Rx2 = (TX2, RX1)` ($\lambda/2$ vertical), plus optional 4-Rx azimuth sharpening (`TX1, RX1..RX4`).
- **77 GHz Chirp Profile (`configs/awr1843_indoor_motion.cfg`):**
  - 2.0 GHz effective bandwidth ($\Delta d \approx 0.075\text{ m}$, ~4.8 m max range), 128 ADC samples, 64 TDM loops ($\Delta v \approx 0.077\text{ m/s}$, $v_{\max} \approx 2.45\text{ m/s}$), 10 Hz frame rate.
- **Three Acquisition Backends (`src/drivers/`):**
  - **Backend A (`dca1000_driver.py`):** Raw 16-bit complex LVDS UDP stream (`192.168.33.30:4098`) & `.bin` file replay.
  - **Backend B (`uart_driver.py`):** Standalone USB-UART CLI (`/dev/ttyACM0` @ 115200) & mmWave SDK TLV stream (`/dev/ttyACM1` @ 921600).
  - **Backend C (`simulator.py`):** Physics-based 77 GHz synthetic simulator covering all Fig. 15 velocity scenarios (including spinning fan clutter), tangential walking, and the Fig. 19 continuous 6-step room sequence.
- **DSP & Classifier (`src/dsp/`):**
  - 2D Range-Doppler FFT with static clutter removal ($v=0$ suppression), TDM Doppler compensation, horizontal/vertical Range-Angle beamforming (`e^{-j\pi\sin\theta}` exact or literal toggle), composite `cRD`, `µRD` / `MDS(v, n)`, `µRA_V` / `HS(h_q, n)`, and three-stage threshold classifier with temporal majority smoothing.
- **Real-Time Web Dashboard (`src/app/`):**
  - FastAPI + WebSocket 10 Hz streaming UI with 5 live panels and interactive **Calibrate Furniture Zone** persistence to `configs/room_profile.yaml`.

## Quickstart (Fedora Linux)

1. Run the Fedora setup script (groups, udev rules, firewalld port `4098/udp`, Python `.venv`):
   ```bash
   ./setup_fedora.sh
   ```
   If using a DCA1000EVM card on Ethernet interface `enp3s0`:
   ```bash
   ./setup_fedora.sh --configure-dca1000-nic enp3s0
   ```

2. Launch the real-time dashboard (simulator mode by default):
   ```bash
   .venv/bin/uvicorn src.app.server:app --host 127.0.0.1 --port 8000
   ```
   Open `http://127.0.0.1:8000` in your browser.

3. Switch to hardware mode via `POST /api/source` or environment variables:
   ```bash
   RADAR_SOURCE=uart .venv/bin/uvicorn src.app.server:app --host 127.0.0.1 --port 8000
   ```

4. Run the verification suite:
   ```bash
   .venv/bin/pytest -v
   ```
