# DMMV-C1 Digital Twin

A validated, physics‑based digital twin of the DMMV-C1 – a hydrogen‑powered dual‑mode vehicle that drives on roads, takes off vertically, transitions to wing‑borne cruise, and lands again.

## Project Overview

This repository contains the complete simulation stack for the DMMV-C1, from the frozen mass book to the certified 6‑DOF full‑mission simulation. Every module is built from first principles and has passed a rigorous audit (Phases 01–07).

**Key results:**
- Full 13 km mission: **542.8 s** – ground → takeoff → transition → cruise → reverse transition → landing → ground
- Cruise altitude hold: **±2.1 m**
- Landing touchdown: **0.31 m/s** (limit 0.5 m/s)
- Hydrogen consumed: **0.236 kg** (10 km cruise)
- Battery final SoC: **74.1%**
- All structural risks closed with **>27% margins**

## Repository Structure

| Directory | Content |
|-----------|---------|
| `mass_book/` | Frozen mass budget, inertia tensor, CG |
| `propulsion_energy/` | Fuel cell, battery, motor, pusher models |
| `ground_drive/` | Ground vehicle dynamics, PID, FSM |
| `autonomous_ground/` | Autonomy FSM, perception, path planning |
| `transition/` | Wing aerodynamics, transition control |
| `full_mission/` | 6‑DOF dynamics, SAS, mission sequencer, main simulation |
| `hil_cpp/` | Hardware‑in‑the‑loop C++ port (Phase 7) |
| `results/` | Sample output CSVs |
| `vault/` | Complete architecture document archive |

## How to Run

Install dependencies:
```bash
pip install numpy
