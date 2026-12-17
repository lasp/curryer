# Review rules

What a reviewer checks in this repository beyond what the tools check. Each entry holds its rule's
wording, the lines that start with `>`, and this is the only copy. The other lines say where the rule
came from, when not to apply it, and an example. **Budget: 300 lines.** How a rule is admitted and
retired is set by the lasp-dev plugin, `standards/dials.md` in lasp/dev-tools.

### R-001 · Generic code carries no mission's names, defaults or conventions

tier: reviewer · status: provisional · since: 2026-12 · evidence: pr-0186, pr-0160 (medley56), pr-0133 (maxineofficial), pr-0157 (mwatwood-cu), pr-0188 (mmaclay)

> Code outside a mission's own module takes that mission's specifics as inputs: no mission name,
> default or single-mission convention in its fields, outputs or docs, so that any mission can use it
> without editing the library.

Do not flag: a module, test or example named for its mission; a convention credited to a general standard such as NAIF or CERES.
scope: curryer/*.py
example: fires on curryer#186 PRRT_kwDOLC3TPc6fVX5l; not on curryer#186@1c90b6c curryer/compute/geometry.py::_provider_moon_geometry "a unit vector in the instrument's FOV frame"

### R-002 · A condition that invalidates the result raises

tier: reviewer · status: provisional · since: 2026-12 · evidence: pr-0098, pr-0133, pr-0078 (maxineofficial), pr-0159 (medley56), pr-0070 (BStoneLASP); AI-drafted asks in pr-0170 and pr-0172 were changed as asked

> When an input is missing, malformed or fails to load, the code raises and names what failed. It does
> not return None, an empty value or NaN, or catch the error and carry on, because a stopped run gets
> fixed and a silently wrong product gets published.

Do not flag: NaN for a point with no valid answer, such as a view that misses the Earth, when the docstring says so; an absent optional input whose meaning the docstring gives.
scope: curryer/*.py
example: fires on curryer#98 PRRT_kwDOLC3TPc5ljfcw; not on curryer#98@fe79c61 curryer/correction/monte_carlo.py::_load_calibration_data "if los_vectors_cached is None:"

### R-003 · An input is checked where it enters

tier: reviewer · status: provisional · since: 2026-12 · evidence: pr-0176 (medley56), pr-0133 (maxineofficial); AI-drafted asks in pr-0172 and pr-0206 were changed as asked

> A value with limits (a range, an ordered window, an allowed directory, a required field) is checked
> once, at the public call or at construction, so that a bad value fails there with a clear message and
> not deep inside a later step.

Do not flag: a check that needs data available only later, when the docstring says so; a check the entry point already made.
scope: curryer/*.py
example: fires on curryer#176 PRRT_kwDOLC3TPc6ZYTuT; not on curryer#176@74bfe37 curryer/kernels/cache.py::clear_cache "raise ValueError("

### R-004 · A docstring lists every parameter and the return, and says what each value means

tier: reviewer · status: provisional · since: 2026-12 · evidence: pr-0070 (BStoneLASP), pr-0078, pr-0098, pr-0133 (maxineofficial), pr-0159, pr-0160, pr-0186 (medley56)

> A function or class has a NumPy-format docstring with each parameter, the return and what raises. It
> states the unit, frame and reference point of a number, and the columns or keys a table or dict must
> have, because a caller cannot see them in the signature.

Do not flag: a private helper of a few lines whose signature says all of it.
scope: curryer/*.py
example: fires on curryer#160 PRRT_kwDOLC3TPc6MVZqa; not on curryer#160@8cf7408 curryer/compute/geometry.py::sc_radius "Units are arbitrary"

### R-005 · A fixed set of choices is an enum

tier: reviewer · status: provisional · since: 2026-12 · evidence: pr-0169, pr-0172 (medley56), pr-0159 (mwatwood-cu); declined in pr-0133 for values that vary per kernel template

> An argument that takes one of a fixed set of values is an enum, a string enum where plain strings must
> keep working. A misspelled choice then fails at once instead of selecting nothing, and the choices are
> listed in one place.

Do not flag: a free-form string whose values the caller's files define.
scope: curryer/*.py
example: fires on curryer#172 PRRT_kwDOLC3TPc6ZXm2X; not on curryer#172@f019d47 curryer/spicierpy/ext.py::KernelType "SPICE kernel-pool type categories"

### R-006 · Values passed together are a typed class, not a string-keyed dict

tier: reviewer · status: provisional · since: 2026-12 · evidence: pr-0098, pr-0133 (maxineofficial; declined there once, for flexibility), pr-0160 (mwatwood-cu)

> Values that travel together, or a long parameter list, become a dataclass, named tuple or model. A
> dict that needs particular string keys hides what a function requires, and a wrong key is found only
> when it is read.

Do not flag: a dict whose keys are data, such as names read from a file.
scope: curryer/*.py
example: fires on curryer#160 PRRT_kwDOLC3TPc6NVR9o; not on curryer#160@8cf7408 curryer/compute/geometry.py::_ProviderResults "rather than string keys into a dict"

### R-007 · An existing constant or helper is reused, not restated

tier: reviewer · status: provisional · since: 2026-12 · evidence: pr-0070 (BStoneLASP), pr-0160 (mwatwood-cu), pr-0172 (medley56); an AI-drafted ask in pr-0177 was changed as asked

> A constant, calculation or retry policy the package already has is imported, and logic two modules need
> lives in one shared helper. A second copy drifts from the first with nothing failing.

Do not flag: a value restated in a test on purpose, so that the test fails when the source changes.
scope: curryer/*.py, tests/**.py
example: fires on curryer#70 PRRT_kwDOLC3TPc5gKUYV; not on curryer#177@0e6f265 curryer/kernels/discovery.py::find_most_recent_naif_kernel "cache.get_with_retries("

### R-008 · A fallback that changes the result issues a warning

tier: reviewer · status: provisional · since: 2026-12 · evidence: pr-0176, pr-0159 (medley56), pr-0107 (maxineofficial); an AI-drafted ask in pr-0177 was changed as asked

> When the code uses something other than what was asked for, such as an older copy, it issues a warning
> through the warnings module and not only a log message, so that callers and tests can see it and turn
> it into an error.

Do not flag: progress and status logging; a fallback the caller asked for.
scope: curryer/*.py
example: fires on curryer#176 PRRT_kwDOLC3TPc6ZYhUC; not on curryer#176@74bfe37 curryer/kernels/cache.py::fetch "using stale cached copy: {entry}"

### R-009 · A name says what the thing is

tier: reviewer · status: provisional · since: 2026-12 · evidence: pr-0133, pr-0160 (medley56), pr-0133 (maxineofficial), pr-0160, pr-0161 (mwatwood-cu); declined in pr-0160, where a docstring credit was kept instead

> A function, field, class, module or test is named for what it holds or does, at the scope it has. A
> name that suggests a different shape, kind or extent misleads every later reader.

Do not flag: an established public name kept for compatibility.
scope: curryer/*.py, tests/**.py
example: fires on curryer#160 PRRT_kwDOLC3TPc6MVTHH; not on curryer#160@8cf7408 curryer/compute/geometry.py::_ProviderResults.boresight_intersection "ray_intersect_ellipsoid(self.boresight"

### R-010 · A rename is finished in the same change

tier: reviewer · status: provisional · since: 2026-12 · evidence: pr-0089 (maxineofficial, mmaclay), pr-0105 (maxineofficial)

> A replaced public name stays as an alias marked deprecated, and names its replacement. The package's
> own code, tests, log messages and docs move to the new name in the same change, so that outside users
> get time to move and nobody meets two names for one thing.

Do not flag: a private name with no other caller; an old name in a changelog or a deprecated alias.
scope: curryer/*.py, tests/**.py
example: fires on curryer#89 PRRT_kwDOLC3TPc5jfTpl; not on curryer#89@2ab4f66 curryer/compute/spatial.py::pixel_vectors "Boresight vector is queried from the instrument kernel"

### R-011 · Code lives in the module for its job

tier: reviewer · status: provisional · since: 2026-12 · evidence: pr-0176 (medley56), pr-0133 (maxineofficial), pr-0159 (mwatwood-cu), pr-0070 (BStoneLASP); declined in pr-0070 for documented placeholders

> A helper sits in the module whose job it serves, a general one in a shared module, and code only tests
> use in the tests. Code in an unrelated module is hard to find, gets written twice, and ties together
> modules that should be independent.

Do not flag: a small private helper used only in the module it sits in.
scope: curryer/*.py
example: fires on curryer#176 PRRT_kwDOLC3TPc6ZYYyz; not on curryer#176@74bfe37 curryer/utils.py::package_version "Installed version of this package"

### R-012 · Changed behavior has a test that would fail without the change

tier: reviewer · status: provisional · since: 2026-12 · evidence: pr-0113 (maxineofficial, twice), pr-0089 (maxineofficial), pr-0160 (mwatwood-cu); declined in pr-0107 for Windows-only paths; AI-drafted asks in pr-0172 were changed as asked

> A fix or new behavior comes with a test of the path that changed, its error path included, and of the
> hand-off between steps when the fault was there. Coverage of nearby lines does not show that the
> change works.

Do not flag: a refactor the existing tests already cover; a platform path the test run cannot reach.
scope: curryer/*.py, tests/**.py
example: fires on curryer#113 PRRT_kwDOLC3TPc5qoRHO; not on curryer#113@8a8b7a8 tests/test_correction/test_correction.py::CorrectionUnifiedTests.test_offset_time_unit_conversion_integration "The end-to-end pipeline produces correct results"

### R-013 · Tests mock cloud services

tier: reviewer · status: provisional · since: 2026-12 · evidence: pr-0133 (medley56; deferred there), pr-0176 (medley56)

> A test of code that talks to a cloud service runs against a mock, so that it runs everywhere, needs no
> credentials and cannot touch real data. Skipping when credentials are absent leaves the code untested.

Do not flag: a test a person must select by name or option, whose docstring says it needs live access.
scope: tests/*.py
example: fires on curryer#133 PRRT_kwDOLC3TPc6FxwDd; not on curryer#176@74bfe37 tests/test_kernels/test_kernels_cache.py::CacheTestCase._moto_s3 "inside @mock_aws"

### R-014 · A change users can see updates the changelog and user docs

tier: reviewer · status: provisional · since: 2026-12 · evidence: pr-0089 (maxineofficial), pr-0206 (mwatwood-cu); an AI-drafted ask in pr-0177 was changed as asked

> A new, changed, fixed or deprecated public behavior has a changelog entry that says what changed for
> the user and its effect on results, and the user docs that describe it are corrected in the same
> change.

Do not flag: internal refactors, tests and tooling.
scope: curryer/*.py, docs/source/**.md
example: fires on curryer#89 PRRT_kwDOLC3TPc5jgB4W; not on curryer#177@0e6f265 curryer/spicetime/leapsecond.py::update_file "version-independent, so it survives package upgrades"

### R-015 · Comments describe the code, not how it was written

tier: reviewer · status: provisional · since: 2026-12 · evidence: pr-0133 (medley56), pr-0089 (maxineofficial: the author said it was left over from AI help)

> Committed code, tests and comments hold no prompt text, words addressed to whoever asked for the
> change, or account of how it was made. Such text means nothing to a later reader and goes out of date.

Do not flag: documentation of the project's own agent tooling.
scope: curryer/*.py, tests/**.py
example: fires on curryer#133 PRRT_kwDOLC3TPc6Fxst0; not on curryer#133@a5f4d84 tests/test_correction/test_results.py::test_fmt_rms_finite "_fmt_rms(123.456)"

### R-016 · A test of a SPICE convention runs on a real kernel or a published value

tier: reviewer · status: provisional · since: 2026-12 · evidence: AI-drafted asks in pr-0170 and pr-0172, reviewed by medley56 and changed as asked; override 2026-12-17: a kernel built by the test can repeat the code's own mistake

> When a result depends on a SPICE, frame or time convention, at least one test uses a real kernel or
> a published value. A kernel the test builds holds the same assumption as the code, so it cannot show
> that the assumption is wrong.

Do not flag: tests of array logic that involve no kernel, frame or time convention.
scope: tests/*.py
example: fires on curryer#170 PRRT_kwDOLC3TPc6ZZuPx; not on curryer#170@0590306 tests/test_spicierpy/test_spicierpy_ext.py::ExtTestCase.test_kernel_coverage_pck_moon_alias "moon_pa_de421_1900-2050.bpc"

## Candidates below the criteria

### Functions that do parallel jobs accept the same inputs and raise the same errors
evidence: AI-drafted asks in pr-0170 and pr-0175, reviewed by medley56 and changed as asked
Fails: admission. No person asked for it in their own words.

### A version bound on a dependency says why it is there and when it can go
evidence: pr-0055 (maxineofficial)
prs: pr-0055
Fails: admission. One pull request, and two are needed.

### A change to the public API or a dependency says which downstream users it affects
evidence: pr-0085 (mmaclay)
prs: pr-0085
Fails: admission. One pull request, and two are needed.

### A new helper ships with a caller
evidence: AI-drafted asks in pr-0169 and pr-0175, declined by the author with reasons
Fails: admission. The team accepted the code without it.

### Imports sit at the top of the module
evidence: pr-0070 (BStoneLASP), pr-0133 (maxineofficial), pr-0177 (medley56); declined in pr-0176
prs: pr-0070, pr-0133, pr-0176, pr-0177
Fails: admission. Ruff's PLC0415 can check it. On main it reports 21 places in the package and 185 in the tests.

### Public functions carry type hints
evidence: pr-0098 (maxineofficial), pr-0170, pr-0172 (medley56)
prs: pr-0098, pr-0170, pr-0172
Fails: admission. Ruff's ANN001 and ANN201 can check it. On main they report 518 and 129 places in the package.

### An except clause names the exception it expects
evidence: pr-0070 (BStoneLASP), pr-0078 (maxineofficial)
prs: pr-0070, pr-0078
Fails: admission. Ruff's BLE001 can check it. On main it reports 5 places in the package and 2 in the tests. R-002 covers an error that is caught and hidden.
