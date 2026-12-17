# Curryer codebase guide

For anyone, person or coding agent, changing this repository. How to set up, test and open a pull
request is in [CONTRIBUTING.md](CONTRIBUTING.md). What a review checks is in
[standards/review-rules.md](standards/review-rules.md), and the project's settled choices are in
[standards/decisions.md](standards/decisions.md).

## What curryer is

`lasp-curryer` is a Python library for geolocation: it wraps NAIF SPICE, creates SPICE kernels from
mission data, and computes pointing, ephemeris, geometry and terrain-corrected positions. It also
measures and corrects geolocation error against ground control points.

The goal is that any mission can use it with little SPICE knowledge. Features so far were driven by
particular missions (CLARREO, CTIM, TSIS, Libera), so some mission code remains in `tests/`, `data/`
and `examples/`. New library code is generic. Other projects run curryer in production, so a change
to a public name or a numerical result reaches them.

## Layout

| Path                   | What it does                                                                                                                                                                         |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `curryer/spicierpy/`   | SpiceyPy with some functions replaced by vectorized versions, plus `ext` (kernel loading, coverage, error handling) and `obj` (`Body`, `Spacecraft`, `Instrument`, `Frame`)          |
| `curryer/spicetime/`   | Time conversion, the `SpiceTime` array and leap seconds                                                                                                                              |
| `curryer/kernels/`     | Creates SPK and CK kernels from JSON definitions. Also kernel coverage, NAIF kernel discovery, a download cache and path shortening                                                  |
| `curryer/meta.py`      | `MetaKernel`, a JSON file that lists a mission's kernels and IDs                                                                                                                     |
| `curryer/compute/`     | `pointing`, `ephemeris`, `geometry` (fields requested by name), `spatial` (coordinates, ellipsoid and terrain intersection, angles), `elevation` (DEMs), `footprint` and `constants` |
| `curryer/correction/`  | Geolocation verification and correction. The sub-modules are listed in its `__init__.py`                                                                                             |
| `curryer/tle.py`       | Downloads two-line elements from Space-Track; needs credentials                                                                                                                      |
| `examples/correction/` | Runnable verification and correction scripts                                                                                                                                         |
| `docs/source/`         | The published documentation                                                                                                                                                          |
| `standards/`           | Review rules, decisions, terminology and the lasp-dev plugin's settings                                                                                                              |

## What to know before changing code

### SPICE

- Import SPICE as `from curryer import spicierpy`, never `spiceypy`. A direct import silently skips
  the vectorized versions.
- SPICE keeps loaded kernels in one global pool. Load them with a context manager, so that they are
  unloaded afterwards:

  ```python
  from curryer import meta

  mkrn = meta.MetaKernel.from_json("tests/data/ctim/ctim_v01.kernels.tm.json", relative=True, sds_dir="data/generic")
  with mkrn.load():
      ...
  ```

- SPICE limits a kernel path to 80 characters. `kernels/path_utils.py` shortens longer ones through
  `/tmp`, or the directory in `CURRYER_TEMP_DIR`.
- Creating kernels runs NAIF's `mkspk` and `msopck`, which must be on `PATH`.

### Time

The internal format is uGPS: `int64` microseconds since 1980-01-06T00:00:00 UTC. Convert with
`spicetime.adapt`:

```python
from curryer import spicetime

ugps = spicetime.adapt(["2021-06-10T10:00", "2021-06-10T12:00"], from_="utc", to="ugps")
```

It accepts `ugps`, `gps`, `et`, `tai`, `utc` (or `iso`) and `dt64`, and `epoch` with the epoch named as well.

### Units

Distances in `compute/` are in kilometers by default. Angles are in radians or degrees depending on the
function, and its `degrees` default says which. Physical constants come from `compute/constants.py`.

### Correction

- `GeolocationSetup` holds what is fixed for a mission, `Sweep` the parameters to vary, and
  `OutputConfig` the output. `load_config_files(path)` reads all three from one JSON file.
- `run_correction(setup, sweep, inputs, work_dir, output=None)` runs the sweep and returns a
  `CorrectionResult`. It wraps `loop`, which takes `work_dir` before the inputs.
- `verify(setup, ...)` checks the current alignment without a sweep. Pass every input after `setup`
  by keyword.
- The results are Pydantic v2 models: use `model_dump()`. Leave `aggregate_stats`, an xarray
  dataset, out of JSON.

## Conventions

- Docstrings are in NumPy format.
- Imports go at the top of the module. One deferred to break an import cycle says so in a comment.
- A new `TODO` names its GitHub issue, such as `TODO(#151)`.
- Tests run in random order, so none may depend on another.
- Some dependency bounds in `pyproject.toml` exclude releases with known bugs. Read the `NOTE` beside
  one before changing it.
- Cleanup of mission names, docstrings and the public API goes with other work on the same code, not
  in a change of its own.

## Where to start reading

- `curryer/spicetime/convert.py`: the time formats.
- `curryer/kernels/classes.py`: how a JSON definition becomes a kernel.
- `curryer/compute/spatial.py`: coordinates and intersections.
- `curryer/correction/pipeline.py` and `verification.py`: the two correction entry points.
- `tests/test_compute/test_compute_pointing.py`: an end-to-end example on real kernels.
