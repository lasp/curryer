# Terminology

Names in curryer where two words mean one thing, or a name carries a unit, frame or epoch.

- **uGPS**: `int64` microseconds since 1980-01-06T00:00:00 UTC, curryer's internal time. Parameters named `ugps_times` carry it; `curryer.spicetime.adapt()` converts. pr-0172 chose it for coverage output to match `ext.kernel_coverage`.
- **Correction** (was **Monte Carlo**): the geolocation correction pipeline under `curryer.correction` (pr-0105).
- **Boresight** vs **pointing vectors**: the boresight is the instrument kernel's single `INS<id>_BORESIGHT`; pointing vectors are the per-pixel set (`get_instrument_kernel_pointing_vectors`, formerly `pixel_vectors`). pr-0160 asked that code taking an array of vectors not be named for the boresight.
- **Ground intersection** (not **footprint**): the point where a ray meets the ellipsoid; a footprint has extent (pr-0160).
- **Kernel type** (`ext.KernelType`): the SPICE pool's load-time category (`SPK`, `CK`, `PCK`, `TEXT`), not the file format; a text PCK reports as `TEXT` (pr-0169, pr-0172).
