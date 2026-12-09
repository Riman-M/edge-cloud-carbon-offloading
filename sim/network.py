"""Energy of moving a task's input between sites.

Two models, both from the design note:
- power model (primary): only the marginal term of the fixed-line core
  transmission power model, 0.03 W per Mbps (Mytton, Lunden and Malmodin,
  2024). Energy per bit is 0.03 W / 1e6 bit/s, so the link rate cancels.
- intensity model (upper bound): 0.06 kWh/GB in 2015, halving every two years
  (Aslan et al., 2018), projected to the study year. 1 GB = 1e9 bytes.
"""

MARGINAL_W_PER_MBPS = 0.03
ASLAN_KWH_PER_GB_2015 = 0.06
ASLAN_BASE_YEAR = 2015
ASLAN_HALVING_YEARS = 2.0
J_PER_KWH = 3.6e6


def joules_per_byte_power_model() -> float:
    joules_per_bit = MARGINAL_W_PER_MBPS / 1e6
    return joules_per_bit * 8


def joules_per_byte_intensity_model(year: int) -> float:
    if year < ASLAN_BASE_YEAR:
        raise ValueError("the intensity model is projected forward from 2015 only")
    kwh_per_gb = ASLAN_KWH_PER_GB_2015 * 0.5 ** ((year - ASLAN_BASE_YEAR) / ASLAN_HALVING_YEARS)
    return kwh_per_gb * J_PER_KWH / 1e9


def joules_per_byte(model: str, year: int) -> float:
    if model == "power":
        return joules_per_byte_power_model()
    if model == "intensity":
        return joules_per_byte_intensity_model(year)
    raise ValueError(f"unknown network energy model: {model}")
