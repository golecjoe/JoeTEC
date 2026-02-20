# JoeTEC (draft package)

This package contains the retained JoeTEC modules:

- `JoeTEC.map_utils`
- `JoeTEC.mapset_classes`
- `JoeTEC.cosmo`
- `JoeTEC.sims`

## Package layout

- `JoeTEC.map_utils`: masking, plotting, and beam utility functions
- `JoeTEC.mapset_classes`: FITS map container classes and Gaussian fitting helpers
- `JoeTEC.cosmo`: cosmology conversion helpers
- `JoeTEC.sims`: simulation map generator classes

## Install in editable mode

```bash
pip install -e .
```

## Usage examples

```python
from JoeTEC.map_utils import make_mask_enmap, plot_enmap
from JoeTEC.sims import WhiteNoiseMapGenerator

mask = make_mask_enmap(testmap, radius_deg=0.1)
gen = WhiteNoiseMapGenerator(
    map_size_deg=1.0,
    pix_size_deg=1.0 / 3600.0,
    wn_level_uKcmb=10.0,
)
```

## Notes

- This draft keeps legacy behavior but now exposes concrete modules directly.
