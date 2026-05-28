# Machine Learning Based Predictive Maintenance and Fault Diagnosis for Rotating Machinery

**Course:** B.Sc. Computer Science – Study Project (Phase 1)  
**Student:** Samyukta Nair | ID: 2023EBCS234  
**Supervisor:** Dr. Uma Sankara Rao  

---

## Project Overview

Rotating machinery such as motors, pumps, gearboxes, and spindles are critical components in industrial systems. Unexpected failures lead to production downtime, safety hazards, and high maintenance costs. This project builds a **Machine Learning-Based Predictive Maintenance and Fault Diagnosis System** that analyzes sensor data to detect early signs of failure.

### Two Core Modules
1. **Predictive Maintenance Module** – estimates the likelihood of future failures
2. **Fault Diagnosis Module** – identifies the type of fault present (bearing fault, imbalance, misalignment, tool wear)

---

## Dataset

`rotating_machinery_dataset.csv` — 5,200 records of simulated rotating machinery sensor readings

| Feature | Description |
|---|---|
| timestamp | Date and time of reading |
| machine_id | Machine identifier (M1, M2, M3) |
| vibration_x/y/z | Vibration in 3 axes (mm/s) |
| temperature_bearing | Bearing temperature (°C) |
| temperature_motor | Motor temperature (°C) |
| rotation_speed_rpm | Rotational speed (RPM) |
| current_ampere | Motor current draw (A) |
| voltage_volt | Supply voltage (V) |
| oil_pressure_bar | Oil/lubrication pressure (bar) |
| load_percent | Machine load (%) |
| fault_label | 0 = Normal, 1–4 = Fault types |
| fault_type | Normal / Bearing_Fault / Imbalance / Misalignment / Tool_Wear |

---
