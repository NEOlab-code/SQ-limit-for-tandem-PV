# generalized-tandem-sq-benchmarking

It is organized so it can be pushed directly to GitHub with minimal cleanup.

## Repository contents

- `data/experimental_milestones.csv`  
  Curated benchmark metrics for the perovskite/silicon and all-perovskite tandem reports used in the manuscript.
- `data/derived_metrics.csv`  
  Platform-normalized recoveries, open-circuit gaps, and finite-current diagnostics derived from the adopted guide curves.
- `data/voc_loss_diagnostics.csv`  
  Compact table used for the cross-platform loss-cartography figure.
  - `data/figure2_curve_points`  
  - `data/figure2_curve_summary`  
  Data for Figure 2
  - `data/figure3_curve_points`  
  - `data/figure3_curve_summary`  
  Data for Figure 3 
  - `data/figure4_components_long`  
  - `data/figure4_raw_data`  
  Data for Figure 4
- `src/tandem_sq/reconstruction.py`  
  One-diode J-V reconstruction utilities that preserve the reported Voc, Jsc, and FF.
- `src/tandem_sq/benchmarks.py`  
  Definitions of the perovskite/silicon device-aligned envelope, the all-perovskite step-SQ guide curve, and the bookkeeping constants.
- `src/tandem_sq/plotting.py`  
  Figure-generation functions for the main manuscript, including the theory hierarchy, both platform overlays, the cross-platform loss cartography, and the TOC graphic.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
python scripts/export_tables.py
python scripts/build_figures.py
```


## Notes on interpretation

The J-V overlays are **phenomenological reconstructions**, not unique device-physics fits. They are used to visualize how reported tandem milestones sit relative to platform-specific guide curves.

The repository intentionally separates:

- a matched-etendue radiative reference,
- the one-sun etendue penalty,
- a device-realistic radiative edge-shape term when public data allow it,
- the remaining post-radiative open-circuit deficit,
- finite-current penalties quantified through pseudo-PCE, pFF, or EL-derived diagnostics.

By construction, strict series-resistance loss at open circuit is zero and is never folded into a Voc decomposition.

## Suggested GitHub release checklist

1. Verify all final paper metadata and page ranges against the accepted manuscript.
2. Add a DOI or Zenodo badge after the first public release.
3. Replace placeholder author/contact metadata with the final author list.
4. Add a spectral generalized-detailed-balance module if subcell-resolved absorptance and luminescence spectra are to be released.

## License

Released under the MIT License.
