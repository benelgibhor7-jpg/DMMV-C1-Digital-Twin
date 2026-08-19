
---

## `propulsion_energy/` Folder

### `fuel_cell_model.py`

```python
"""
PEM Fuel Cell Model – Aqua‑Flux Standard Cartridge
150 kW gross, 55% LHV efficiency.
"""
import numpy as np

class FuelCell:
    def __init__(self, max_power_kW=150.0, efficiency=0.55, LHV_kJ_per_kg=120000):
        self.max_power = max_power_kW * 1000  # W
        self.efficiency = efficiency
        self.LHV = LHV_kJ_per_kg  # kJ/kg

    def hydrogen_flow(self, power_kW):
        """Return H₂ mass flow in kg/s for given electrical power."""
        if power_kW <= 0:
            return 0.0
        power_W = power_kW * 1000
        chem_power = power_W / self.efficiency  # W
        mass_flow = chem_power / (self.LHV * 1000)  # kg/s (since LHV in kJ/kg)
        return mass_flow

    def power_from_h2(self, mass_flow_kg_s):
        """Return electrical power (kW) from H₂ mass flow."""
        chem_power = mass_flow_kg_s * self.LHV * 1000  # W
        return chem_power * self.efficiency / 1000  # kW

# Spool‑up model (first‑order lag)
def fc_spool(target_power_kW, current_power_kW, dt, tau=0.3):
    """Simulate fuel cell power ramp with time constant tau (seconds)."""
    error = target_power_kW - current_power_kW
    return current_power_kW + error * dt / tau
