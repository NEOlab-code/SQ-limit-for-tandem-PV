from __future__ import annotations

from typing import Dict

import pandas as pd

IDEAL_ENVELOPES: Dict[str, Dict[str, float]] = {
    'perovskite_si': {
        'voc_v': 2.144,
        'jsc_ma_cm2': 22.17,
        'ff_pct': 90.2,
        'pce_pct': 42.8,
        'label': 'Perovskite/Si device-aligned envelope',
    },
    'all_perovskite': {
        'voc_v': 2.610,
        'jsc_ma_cm2': 18.67,
        'ff_pct': 90.2,
        'pce_pct': 44.0,
        'label': 'All-perovskite 1.78/1.25 eV step-SQ guide',
    },
}

BOOKKEEPING: Dict[str, Dict[str, float]] = {
    'perovskite_si': {
        'deltaV_et_mv': 560.0,
        'deltaV_rad_edge_mv': 96.0,
    },
    'all_perovskite': {
        # The all-perovskite guide curve is already taken as a bandgap-specific step-SQ ceiling.
        # Therefore the radiative edge-shape term is not yet separated from public benchmark data.
        'deltaV_et_mv': 560.0,
        'deltaV_rad_edge_mv': 0.0,
    },
}


def add_platform_metrics(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result['pseudo_pce_gap_abs'] = result['pseudo_pce_pct'] - result['pce_pct']
    result['pff_gap_abs'] = result['pseudo_ff_pct'] - result['ff_pct']
    result['pseudo_voc_gap_mv'] = 1000.0 * (result['pseudo_voc_v'] - result['voc_v'])
    result['el_voc_gap_mv'] = 1000.0 * (result['el_voc_v'] - result['voc_v'])

    recovery_voc = []
    recovery_jsc = []
    recovery_ff = []
    recovery_pce = []
    post_rad_gap = []
    matched_ref_voc = []

    for _, row in result.iterrows():
        env = IDEAL_ENVELOPES[row['platform']]
        bk = BOOKKEEPING[row['platform']]
        recovery_voc.append(100.0 * row['voc_v'] / env['voc_v'])
        recovery_jsc.append(100.0 * row['jsc_ma_cm2'] / env['jsc_ma_cm2'])
        recovery_ff.append(100.0 * row['ff_pct'] / env['ff_pct'])
        recovery_pce.append(100.0 * row['pce_pct'] / env['pce_pct'])
        post_rad_gap.append(1000.0 * (env['voc_v'] - row['voc_v']))
        matched_ref_voc.append(env['voc_v'] + 1e-3 * (bk['deltaV_et_mv'] + bk['deltaV_rad_edge_mv']))

    result['voc_recovery_pct'] = recovery_voc
    result['jsc_recovery_pct'] = recovery_jsc
    result['ff_recovery_pct'] = recovery_ff
    result['pce_recovery_pct'] = recovery_pce
    result['post_rad_voc_gap_mv'] = post_rad_gap
    result['matched_ref_voc_v'] = matched_ref_voc
    return result
