# Suspension Ride Tuning on Real Roads

Choosing a spring and damper is a trade-off: soft settings feel comfortable, but the tyre load starts to fluctuate and grip suffers. This project puts numbers on that trade-off using **standard random road profiles (ISO 8608)** and the **human comfort weighting from ISO 2631-1**, instead of a single bump. It then picks a balanced tune for a quarter-car model.

![Comfort and road-holding maps and the trade-off curve](figures/tuning_C_80kmh.png)

**Result (class C road, 80 km/h):** softening the spring from 20 to 13 kN/m and the damper from 1500 to 1300 N·s/m improves comfort by **9 %** (Wk-weighted RMS acceleration 1.32 → 1.21 m/s²) for a **4 %** loss in road holding, with suspension travel well inside its limit. Best grip needs about 2300 N·s/m (ζ ≈ 0.46), while best comfort wants very light damping (ζ ≈ 0.10) and makes the road-holding figure 70 % worse. No single damper setting wins both.

## The engineering problem

| | |
|---|---|
| Model | Linear 2-DOF quarter car: 300 kg body, 40 kg wheel, 200 kN/m tyre |
| Baseline | Spring 20 kN/m, damper 1500 N·s/m (body mode 1.24 Hz, wheel hop 11.8 Hz) |
| Road | ISO 8608 random profile, class C ("average"), at 80 km/h; class D at 60 km/h also run |
| Comfort | ISO 2631-1 Wk-weighted RMS vertical body acceleration |
| Road holding | RMS dynamic tyre load ÷ static wheel load |
| Constraints | RMS suspension travel ≤ 25 mm; spring no softer than a 1.0 Hz body mode (static sag) |
| Search | 31 springs (10–40 kN/m) × 58 dampers (300–6000 N·s/m) |

| Tune | Spring (kN/m) | Damper (N·s/m) | Comfort (m/s²) | Road holding | Travel (mm) |
|---|---:|---:|---:|---:|---:|
| Baseline | 20 | 1500 | 1.32 | 0.254 | 11.3 |
| Best comfort | 13 | 400 | 0.84 | 0.429 | 21.8 |
| Best road holding | 21 | 2300 | 1.59 | 0.241 | 9.1 |
| **Balanced** (grip within 10 % of best) | 13 | 1300 | **1.21** | **0.265** | 12.1 |

On a poor (class D) road at 60 km/h the same balanced tune gives 2.09 vs 2.29 m/s² for the baseline (`figures/tuning_D_60kmh.*`).

## Method

* Equations of motion solved in the frequency domain: complex transfer functions from road height to body acceleration, suspension travel and tyre force
* Random-vibration theory: RMS response = √( ∫ |H(f)|² S_road(f) df ), with the road's time-domain PSD from ISO 8608 at the chosen speed
* ISO 2631-1 Wk weighting built from the standard's filter definitions (`ride/iso2631.py`)
* Road profiles for time-domain checks synthesised by the standard sum-of-cosines method with random phases

## Validation

Three independent checks (`python validate.py`):

1. **Natural frequencies:** the eigen-solver gives 1.238 Hz and 11.81 Hz, matching the decoupled hand calculation (1.239 Hz, 11.80 Hz).
2. **Road synthesis:** the Welch PSD of a 4 km synthesised class C road lies on the ISO 8608 target line.
3. **Two solution methods agree:** a time-domain simulation over that road gives RMS body acceleration, travel and tyre force within **0.13 %, 0.41 % and 0.05 %** of the frequency-domain answer.

![Validation](figures/validation.png)

## Limitations

* Linear springs, dampers and tyre; no bump stops, and the tyre never leaves the road (fine while road holding is well below 1)
* Quarter car only: no pitch or roll, no seat; comfort is at the body, not at the passenger
* Same damping in bump and rebound

## Run it

```bash
pip install -r requirements.txt
python validate.py                                  # the three checks (~20 s)
python tuning_study.py                              # class C road at 80 km/h (~10 s)
python tuning_study.py --road "D (poor)" --speed 60
python tuning_study.py --travel-limit 20 --min-body-freq 1.2
```

## Project structure

```
ride/model.py      quarter-car equations, natural frequencies, transfer functions
ride/road.py       ISO 8608 road PSD and profile synthesis
ride/iso2631.py    ISO 2631-1 Wk comfort weighting
ride/metrics.py    RMS comfort, road holding and travel from the road PSD
validate.py        the three checks
tuning_study.py    spring / damper search and figures
```

## About

Mechanical engineer working in vibration, CFD, FEA and numerical simulation (Python, MATLAB). I take on dynamics and simulation projects. Contact: *[Fiver Link](https://www.fiverr.com/sarmadbokhari)*.
