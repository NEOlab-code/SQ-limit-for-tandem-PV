
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class JVPointSet:
    voltage_v: np.ndarray
    current_ma_cm2: np.ndarray
    nvt_v: float


def ff_from_normalized_voc(v_norm: float) -> float:
    """Green approximation to the ideal fill factor."""
    return (v_norm - math.log(v_norm + 0.72)) / (v_norm + 1.0)


def _exact_ff(v_norm: float) -> float:
    """Maximum normalized power of the ideal one-diode curve."""
    # At the maximum-power point x=Vmp/(n*Vt), stationarity gives
    # x + log(1+x) = Voc/(n*Vt).
    low, high = 0.0, v_norm
    for _ in range(60):
        x = 0.5 * (low + high)
        if x + math.log1p(x) < v_norm:
            low = x
        else:
            high = x
    x = 0.5 * (low + high)
    # Stable ratio even for low normalized open-circuit voltage.
    return (x / v_norm) * math.expm1(x - v_norm) / math.expm1(-v_norm)


def solve_nvt_from_voc_ff(voc_v: float, ff_fraction: float, *, tol: float = 1e-8) -> float:
    """Return n*Vt (in volts) that reproduces the target FF under an ideal one-diode model."""
    if not (0.25 < ff_fraction < 0.95):
        raise ValueError(f"Fill factor fraction out of range: {ff_fraction}")

    low, high = 0.0, 200.0
    for _ in range(200):
        mid = 0.5 * (low + high)
        value = _exact_ff(mid)
        if abs(value - ff_fraction) < tol:
            return voc_v / mid
        if value < ff_fraction:
            low = mid
        else:
            high = mid
    return voc_v / (0.5 * (low + high))


def reconstruct_jv_curve(voc_v: float, jsc_ma_cm2: float, ff_pct: float, *, n_points: int = 400) -> JVPointSet:
    """
    Reconstruct a smooth J-V curve that exactly matches Voc, Jsc, and FF in an ideal one-diode envelope.

    This reconstruction is intended for figure generation, not unique device-physics parameter extraction.
    """
    ff_fraction = ff_pct / 100.0 if ff_pct > 1.0 else ff_pct
    nvt_v = solve_nvt_from_voc_ff(voc_v, ff_fraction)
    voltage_v = np.linspace(0.0, voc_v, n_points)
    j0 = jsc_ma_cm2 / (math.exp(voc_v / nvt_v) - 1.0)
    current_ma_cm2 = jsc_ma_cm2 - j0 * (np.exp(voltage_v / nvt_v) - 1.0)
    current_ma_cm2 = np.clip(current_ma_cm2, 0.0, None)
    return JVPointSet(voltage_v=voltage_v, current_ma_cm2=current_ma_cm2, nvt_v=nvt_v)
