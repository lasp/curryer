# Developer Documentation

## Environment Setup

Development environment requires Poetry 2 or greater. To install all dev dependencies using Poetry:

```bash
poetry install --all-extras
```

We strongly recommend that Poetry is used for all development. However, you can install using Pip:

```bash
pip install .[dev,test]
# If you're using zsh, instead:
pip install .'[dev,test]'
```

## Testing

To run tests using Docker:

```bash
docker build --tag "curryer-tests" --target test . && docker run "curryer-tests"
```

To run locally, you will need to download the third-party files defined in the README, as well as install SPICE binaries.

### Running additional tests

Curryer has some extra tests which rely on DEM files. These do not run by default. To run them, first download the DEM files locally - you can use the [download script](https://github.com/lasp/curryer/blob/main/bin/download_dem.py),
or if you are part of the CLARREO development team, download from the S3 bucket under `clarreo/geolocation/dems`.

Note: these files are temporarily excluded from the repository and not run in our Github actions tests.

To run all the tests that require those files:

```bash
docker build --tag "curryer-tests" --target test . && docker run "curryer-tests" --run-extra
```

## Building Documentation with Sphinx

## Making a Pull Request

See [CONTRIBUTING.md](https://github.com/lasp/curryer/blob/main/CONTRIBUTING.md) for the steps and the
review rules.

```{toctree}
:maxdepth: 1

repo_management.md
```
