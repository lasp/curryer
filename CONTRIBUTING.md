# Contributing to curryer

Bug reports, questions and pull requests are welcome, from inside LASP or out. Please follow the
[LASP code of conduct](https://github.com/lasp/repository-template/blob/main/CODE_OF_CONDUCT.md).

## Report a problem or suggest a change

Open a [GitHub issue](https://github.com/lasp/curryer/issues). For a bug, include the curryer version,
what you ran, what you expected and what happened. For a wrong position or angle, also say which
kernels you loaded. For a large change, open an issue before writing code, so that we can agree on
the approach.

## Set up

You need Python 3.10 or later, and NAIF's `mkspk` and `msopck` on your `PATH` to create kernels. Both
come with the `cspice` package on conda-forge, or from
[NAIF](https://naif.jpl.nasa.gov/naif/utilities.html).

From a clone of the repository, or of your
[fork](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/working-with-forks/fork-a-repo),
in a virtual environment:

```bash
pip install -e ".[dev,test]"
pre-commit install
```

[AGENTS.md](AGENTS.md) explains how the code is laid out and what to know before changing it.

## Make a change

1. Branch from `main`.
2. Write the change with a test that fails without it.
3. Run the tests and checks:

   ```bash
   pytest
   pre-commit run --all-files
   ```

4. If users will notice the change, add it to `docs/source/changelog.md` and correct any page in
   `docs/source/` that describes the old behavior.

`pytest` skips the tests marked `extra`. Most of those need elevation files, which
`bin/download_dem.py` downloads; run them with `pytest --run-extra`. Two others download
from the NAIF website. The default run needs no network access and no AWS credentials.

New tests go in `tests/test_<module>/`, and tests of one mission's data in a folder named for the
mission.

## Open a pull request

Fill in the [template](.github/PULL_REQUEST_TEMPLATE.md), which GitHub adds to the description, and go
through its checklist before you ask for a review. Start with a few sentences that stand on their own:
what was wrong or missing, who it affected, and what the pull request does about it. Many people read
only that part.

One maintainer must approve. Then rebase onto `main`, and the pull request is squash merged.

## The standards

[`standards/`](standards/) holds what we have agreed on. These are plain files, and you need no tool to
read them.

- [Review rules](standards/review-rules.md): what a reviewer checks beyond the automatic checks. Each
  rule's wording is the lines that start with `>`.
- [Decisions](standards/decisions.md): choices already made, so that a review need not repeat them.
- [Terminology](standards/terminology.md): words with a particular meaning here.

To change a rule, open a pull request that edits its file.

Maintainers: releases are described in
[repository management](docs/source/repo_management.md).
