# 🏔️ Landslide Risk Prediction System

Real-time landslide risk monitoring using **2 IoT sensors + 1 buzzer**,
a **RandomForest ML model**, and a live web dashboard.

---

## IoT Hardware

| Device | Role |
|---|---|
| Soil Moisture Sensor | Measures volumetric soil water content (0.0 – 1.0) |
| Vibration Sensor | Detects seismic / ground movement amplitude |
| Buzzer | Hardware alert — ON when HIGH RISK is detected |

The ML model uses **exactly 2 features**: `moisture` and `vibration`.
The buzzer state is read from the device and shown on the dashboard directly.

---

## Project Structure

```
project_root/
│
├── backend/
│   ├── app.py            ← Flask API  (/predict, /health)
│   ├── utils.py          ← fetch_sensor_data() — dummy or live IoT
│   ├── config.py         ← IoT URL, Flask settings
│   ├── generate_model.py ← Creates a test model.pkl (run once)
│   └── model/
│       └── model.pkl     ← Your trained RandomForest model
│
├── frontend/
│   ├── index.html        ← Dashboard: Risk + Moisture + Vibration + Buzzer
│   ├── script.js         ← API calls, dynamic UI, auto-refresh, error handling
│   └── style.css         ← Dark geo-tech dashboard theme
│
├── requirements.txt
└── README.md
```

---

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 2. Set up the model

**If you already have model.pkl** — copy it in:

```bash
cp /path/to/your/model.pkl project_root/backend/model/model.pkl
```

Your model must have been trained with feature columns named
`moisture` and `vibration` **in that order**.

**If you don't have a model yet** — generate a placeholder:

```bash
cd backend
python generate_model.py
```

---

## 3. Run the backend

```bash
cd backend
python app.py
```

Server starts at `http://127.0.0.1:5000`

Test it:

```bash
curl http://127.0.0.1:5000/predict
```

Expected response:

```json
{
  "moisture":  0.8,
  "vibration": 3.5,
  "buzzer":    true,
  "risk":      "HIGH RISK"
}
```

---

## 4. Open the frontend

```bash
# Just open the file directly:
open frontend/index.html        # macOS
xdg-open frontend/index.html   # Linux
start frontend/index.html       # Windows

# Or serve with Python:
cd frontend
python -m http.server 8080
# Visit: http://localhost:8080
```

The dashboard auto-refreshes every **30 seconds**.

---

## 5. Connect your real IoT device

Edit `backend/utils.py` — only this file needs to change.

### Option A — ThingSpeak (for ESP32 / Arduino)

1. Create a free channel at [thingspeak.com](https://thingspeak.com)
2. In your device code, publish:
   - `field1` = soil moisture value
   - `field2` = vibration value
   - `field3` = buzzer state (1 = ON, 0 = OFF)
3. Update `backend/config.py`:
   ```python
   THINGSPEAK_URL = "https://api.thingspeak.com/channels/YOUR_ID/feeds/last.json?api_key=YOUR_KEY"
   ```
4. In `utils.py`, comment out the DUMMY block and uncomment **Option A**

### Option B — Local device (ESP32 on your LAN)

Program your ESP32 to serve:

```
GET http://192.168.1.100/sensor
→ {"moisture": 0.72, "vibration": 2.1, "buzzer": 0}
```

Then uncomment **Option B** in `utils.py` and update the IP.

---

## 6. Buzzer wiring note

The Flask API reads the buzzer state **from the IoT device** and displays
it on the dashboard. For automatic hardware buzzer control, program your
microcontroller to turn the buzzer ON whenever it sends a high
`moisture` + `vibration` reading (the device logic, not the Flask server).

---

## 7. API reference

| Route | Method | Description |
|---|---|---|
| `/predict` | GET | Returns sensor readings + risk label |
| `/health`  | GET | Server + model status |

### /predict response

```json
{
  "moisture":  0.8,
  "vibration": 3.5,
  "buzzer":    true,
  "risk":      "HIGH RISK"
}
```

`risk` is either `"SAFE"` or `"HIGH RISK"`.  
`buzzer` is `true` or `false`.

---

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `Model not loaded` | Run `generate_model.py` or place `model.pkl` in `backend/model/` |
| sklearn feature warning | Fixed — `app.py` always wraps input in a named `pd.DataFrame` |
| CORS error in browser | `flask-cors` handles this — confirm all packages are installed |
| `Cannot reach server` | Start Flask first: `python app.py` |
| Buzzer always shows OFF | Your IoT device must send `"buzzer": 1` in the JSON response |
