"""SPICE kernel manager: lifecycle, furnishing tiers, and teardown.

`KernelManager` owns the furnishing state for a processing run: the generic
NAIF kernels (leapsecond, planetary ephemeris, Earth orientation), generated
static mission kernels, and per-granule dynamic kernels, each loaded through
a tier method and unloaded together on teardown. Constructor parameters are
plain, serializable values (paths, strings, numbers) — no live SPICE state —
so a configured manager can be shipped to worker processes and reconstructed
there.

Teardown is targeted by default: only the kernels this manager furnished are
unloaded (in reverse order), leaving kernels furnished by other in-process
SPICE users intact. Callers that own the whole process can opt into clearing
the entire kernel pool instead.

Note the SPICE text-kernel caveat: unloading any text kernel causes SPICE to
clear the kernel pool and re-furnish the remaining text kernels, which drops
kernel-pool variables that were set directly (``pdpool``/``pcpool``/
``pipool``) rather than loaded from a kernel.

@author: Matthew Maclay
"""

import datetime
import hashlib
import logging
import re
import shutil
import tempfile
import typing
from pathlib import Path

from .. import utils
from ..spicierpy import ext
from . import cache, coverage, discovery

logger = logging.getLogger(__name__)

EARTH_ORIENTATION_CHOICES = ("none", "predict", "high_precision", "both")

# Generated-kernel file extension by the kernel type in the config filename
# (e.g. ``mission.fixed_offset.spk.json`` builds a ``.bsp``).
_STATIC_KERNEL_EXTENSIONS = {".spk": ".bsp", ".ck": ".bc"}

# Attributes holding live SPICE state or per-process tier bookkeeping. A
# manager crosses a process boundary as configuration only, so these reset.
_LIVE_STATE_ATTRS = ("_loaded_kernels", "_naif_kernel_files", "_static_kernel_files", "_dynamic_kernel_files")

# Kernel file extensions recognized when a dynamic source is a directory;
# anything else in the directory (manifests, logs, editor droppings) is skipped.
_DYNAMIC_KERNEL_EXTENSIONS = frozenset(
    {".bsp", ".bc", ".bpc", ".bes", ".bds", ".bdb", ".tf", ".ti", ".tls", ".tm", ".tpc", ".tsc"}
)

# Earth-orientation association frame kernel (static filename, no versioning).
NAIF_EARTH_ASSOC_FK_REGEX = r"earth_assoc_itrf93\.tf"

# The generic NAIF set: (filename pattern, rolling) in furnish order. Rolling
# kernels (the Earth-orientation binaries, republished under stable names)
# revalidate against `cache_timeout`; the others never go stale.
_NAIF_BASE_PATTERNS = (
    (discovery.NAIF_LSK_REGEX, False),  # Leapseconds first: time conversions.
    (discovery.NAIF_DE_REGEX, False),
    (discovery.NAIF_PCK_REGEX, False),
)
_NAIF_EOP_FK_PATTERN = (NAIF_EARTH_ASSOC_FK_REGEX, False)
_NAIF_EOP_PREDICT_PATTERN = (discovery.NAIF_EARTH_EXTENDED_PCK_REGEX, True)
_NAIF_EOP_HIGH_PREC_PATTERN = (discovery.NAIF_HIGH_PREC_PCK_REGEX, True)


def _as_targets(targets) -> tuple:
    """Normalize one target or an iterable of them into a tuple.

    Guards the common footgun: a bare object name is a string, which would
    otherwise iterate character by character.
    """
    if isinstance(targets, str | int) or not hasattr(targets, "__iter__"):
        return (targets,)
    return tuple(targets)


class FurnishReport(typing.NamedTuple):
    """What a manager has furnished, what is missing, and over what window.

    Attributes
    ----------
    naif, static, dynamic : tuple of str
        Kernel files furnished by each tier, in load order. A tier that has
        not been loaded is empty.
    missing : tuple of str
        Kernels this manager furnished that are no longer in the SPICE kernel
        pool, meaning another component unloaded or cleared them.
    extras : tuple of str
        Furnished kernels this manager did not load. Empty unless the report
        was asked for them: coexisting SPICE users are expected, not an error.
    coverage : tuple of curryer.kernels.coverage.ObjectCoverage
        Per-target coverage over this manager's kernels. Empty unless targets
        were given, since resolving coverage reads every kernel.
    """

    naif: tuple[str, ...]
    static: tuple[str, ...]
    dynamic: tuple[str, ...]
    missing: tuple[str, ...]
    extras: tuple[str, ...]
    coverage: tuple


def _expand_kernel_directory(directory: Path) -> list:
    """Kernel files directly inside a directory, sorted by name.

    Not recursive: a dynamic kernel directory is a flat drop of one granule's
    kernels, and sorting by name is what makes the furnish order reproducible.
    """
    entries = sorted(
        fn for fn in directory.iterdir() if fn.is_file() and fn.suffix.lower() in _DYNAMIC_KERNEL_EXTENSIONS
    )
    if not entries:
        raise FileNotFoundError(
            f"No kernel files in dynamic kernel directory {directory};"
            f" recognized extensions are {sorted(_DYNAMIC_KERNEL_EXTENSIONS)}"
        )
    return entries


class KernelManager:
    """Manage SPICE kernel furnishing and teardown for a processing run.

    Parameters
    ----------
    generic_kernel_dir : str or pathlib.Path, optional
        Local directory searched for generic NAIF kernels before any
        download. Default: always resolve through the kernel cache.
    naif_url : str, optional
        Base URL of the NAIF server or a mirror. Default: the NAIF
        generic-kernels URL.
    static_config_paths : sequence of str or pathlib.Path, optional
        Kernel-creation JSON configs for the static tier, in furnish order.
    metakernel_path : str or pathlib.Path, optional
        Meta-kernel consumed by the static tier.
    mission_dir : str or pathlib.Path, optional
        Directory of mission kernels referenced by the static configs.
    earth_orientation : str, optional
        Earth-orientation kernel selection: ``"none"``, ``"predict"``,
        ``"high_precision"``, or ``"both"``. With ``"both"``, the predict
        kernel is furnished first and high-precision last, so high-precision
        wins where they overlap. Default="both".
    use_test_naif_url : bool, optional
        Treat `naif_url` as a flat directory (no NAIF subdirectory routing),
        for test servers and single-directory mirrors. Default=False.
    cache_dir : str or pathlib.Path, optional
        Kernel cache directory. Default: the per-version user cache.
    temp_dir : str or pathlib.Path, optional
        Short base directory for temporary files (SPICE's 80-character path
        limit). Default: resolved by `path_utils.get_short_temp_dir`.
    cache_timeout : datetime.timedelta, optional
        Maximum cache age for rolling kernels (e.g. Earth orientation)
        before revalidation. Static kernels (DE, LSK, text PCK) use a long
        age regardless. Default=1 day.
    clear_pool_on_teardown : bool, optional
        On teardown, clear the entire SPICE kernel pool (``kclear``) instead
        of unloading only this manager's kernels. Only appropriate when the
        caller owns every SPICE user in the process. Default=False.

    Examples
    --------
    >>> with KernelManager() as manager:  # doctest: +SKIP
    ...     manager.furnish("mission_v01.tm")
    ...     ...  # SPICE work
    """

    def __init__(
        self,
        generic_kernel_dir: str | Path | None = None,
        naif_url: str | None = None,
        static_config_paths: tuple | list | None = None,
        metakernel_path: str | Path | None = None,
        mission_dir: str | Path | None = None,
        earth_orientation: str = "both",
        use_test_naif_url: bool = False,
        cache_dir: str | Path | None = None,
        temp_dir: str | Path | None = None,
        cache_timeout: datetime.timedelta | None = datetime.timedelta(days=1),
        clear_pool_on_teardown: bool = False,
    ):
        if earth_orientation not in EARTH_ORIENTATION_CHOICES:
            raise ValueError(f"earth_orientation must be one of {EARTH_ORIENTATION_CHOICES}; got {earth_orientation!r}")

        self.generic_kernel_dir = generic_kernel_dir
        self.naif_url = naif_url
        self.static_config_paths = tuple(static_config_paths or ())
        self.metakernel_path = metakernel_path
        self.mission_dir = mission_dir
        self.earth_orientation = earth_orientation
        self.use_test_naif_url = use_test_naif_url
        self.cache_dir = cache_dir
        self.temp_dir = temp_dir
        self.cache_timeout = cache_timeout
        self.clear_pool_on_teardown = clear_pool_on_teardown

        # Live SPICE state: created on first furnish, never serialized.
        self._loaded_kernels: ext.load_kernel | None = None
        self._naif_kernel_files: tuple | None = None
        self._static_kernel_files: tuple | None = None
        self._dynamic_kernel_files: tuple | None = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.unload()

    def __getstate__(self) -> dict:
        """Pickle the configuration only, never live SPICE state.

        A manager reaches a worker process as its constructor parameters and
        furnishes its own kernels there. Carrying the tier bookkeeping across
        would leave the receiving manager believing kernels are furnished in a
        process where they are not, so every loader would skip its work. The
        load-kernel handle must not travel either: it unloads on garbage
        collection, so a copy of it would tear down the original's kernels.
        """
        state = self.__dict__.copy()
        state.update(dict.fromkeys(_LIVE_STATE_ATTRS))
        return state

    @property
    def loaded(self) -> list:
        """Kernel files furnished by this manager, in load order."""
        if self._loaded_kernels is None:
            return []
        return list(self._loaded_kernels.loaded)

    def furnish(self, kernels) -> None:
        """Furnish one or more kernel files, tracking them for teardown.

        Parameters
        ----------
        kernels : str or pathlib.Path or iterable
            Kernel file(s) to furnish, in order (see
            :class:`curryer.spicierpy.ext.load_kernel`).
        """
        if self._loaded_kernels is None:
            self._loaded_kernels = ext.load_kernel(kernels)
        elif isinstance(kernels, str | Path):
            self._loaded_kernels.load(str(kernels))
        else:
            for kernel in kernels:
                self._loaded_kernels.load(str(kernel))

    def unload(self) -> None:
        """Unload this manager's kernels (or the whole pool, if configured).

        The default targeted teardown unloads only the kernels this manager
        furnished, in reverse load order, leaving other in-process SPICE
        users' kernels furnished. With ``clear_pool_on_teardown=True`` the
        entire kernel pool is cleared instead.

        Note: if any unloaded kernel is a text kernel, SPICE clears the
        kernel pool and re-furnishes the remaining text kernels — directly
        set pool variables (``pdpool``/``pcpool``/``pipool``) are dropped.
        """
        if self.clear_pool_on_teardown:
            from .. import spicierpy

            logger.debug("Clearing the SPICE kernel pool (clear_pool_on_teardown=True)")
            spicierpy.kclear()
            self._loaded_kernels = None
        elif self._loaded_kernels is not None:
            self._loaded_kernels.unload(clear=True)
            self._loaded_kernels = None
        self._naif_kernel_files = None
        self._static_kernel_files = None
        self._dynamic_kernel_files = None

    def _naif_kernel_patterns(self) -> list:
        """The NAIF set for this manager's Earth-orientation selection.

        Returns ``(pattern, rolling)`` pairs in furnish order: leapseconds
        first, and the high-precision Earth-orientation kernel last so it
        wins where it overlaps the predict kernel.
        """
        patterns = list(_NAIF_BASE_PATTERNS)
        if self.earth_orientation != "none":
            patterns.append(_NAIF_EOP_FK_PATTERN)
        if self.earth_orientation in ("predict", "both"):
            patterns.append(_NAIF_EOP_PREDICT_PATTERN)
        if self.earth_orientation in ("high_precision", "both"):
            patterns.append(_NAIF_EOP_HIGH_PREC_PATTERN)
        return patterns

    def _resolve_naif_kernel(self, pattern: str, rolling: bool, local_files: list) -> Path:
        """Resolve one NAIF kernel pattern to a local file.

        A match in `generic_kernel_dir` is used directly (no network); the
        most recent (highest-versioned) local match wins. Otherwise the
        kernel is discovered on the server and fetched through the cache,
        with `cache_timeout` as the maximum age for rolling kernels.
        """
        matches = sorted(fn for fn in local_files if re.fullmatch(pattern, fn.name))
        if matches:
            logger.debug("Found local NAIF kernel: %s", matches[-1].name)
            return matches[-1]
        url = discovery.find_latest_naif_kernel_url(pattern, base_url=self.naif_url, flat=self.use_test_naif_url)
        return cache.fetch(url, max_age=self.cache_timeout if rolling else None, cache_dir=self.cache_dir)

    def load_naif_kernels(self) -> None:
        """Furnish the generic NAIF kernel set.

        Leapseconds, planetary ephemeris (DE), planetary constants (text
        PCK), and — per the `earth_orientation` selection — the ITRF93
        association frame kernel plus the predict and/or high-precision
        Earth-orientation binaries, furnished predict-then-high-precision so
        high-precision wins where they overlap.

        Each kernel is taken from `generic_kernel_dir` when a local copy
        exists, otherwise discovered on the NAIF server (or `naif_url`
        mirror) and fetched through the kernel cache. Rolling
        Earth-orientation kernels revalidate after `cache_timeout`; the
        static set never goes stale. Idempotent: repeat calls are no-ops.
        """
        if self._naif_kernel_files is not None:
            logger.debug("NAIF kernels already loaded, skipping")
            return

        local_files = []
        if self.generic_kernel_dir is not None:
            local_files = [fn for fn in Path(self.generic_kernel_dir).iterdir() if fn.is_file()]

        kernel_files = [
            self._resolve_naif_kernel(pattern, rolling, local_files)
            for pattern, rolling in self._naif_kernel_patterns()
        ]

        self.furnish(kernel_files)
        self._naif_kernel_files = tuple(str(fn) for fn in kernel_files)
        logger.info("Loaded %d NAIF kernels", len(kernel_files))

    def _build_static_kernel(self, config_path: Path, leapsecond_kernel: str) -> Path:
        """Build (or reuse) one static kernel from a kernel-creation config.

        Generated binaries are cached keyed on a hash of the config file's
        content, so an edited config always rebuilds and an unchanged one is
        served from the cache without invoking the SPICE utilities. The
        leapsecond kernel is passed explicitly through the config properties
        (the ``leapsecond_kernel`` override) — never through the
        ``LEAPSECOND_FILE_ENV`` environment variable.
        """
        from . import create

        config_path = Path(config_path)
        kernel_type = config_path.suffixes[-2] if len(config_path.suffixes) >= 2 else ""
        if kernel_type not in _STATIC_KERNEL_EXTENSIONS:
            raise ValueError(
                f"Cannot determine kernel type from config filename {config_path.name!r};"
                f" expected one of {sorted(_STATIC_KERNEL_EXTENSIONS)} before the final suffix"
            )
        extension = _STATIC_KERNEL_EXTENSIONS[kernel_type]
        stem = config_path.name.removesuffix("".join(config_path.suffixes[-2:]))
        config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()[:12]

        cache_dir = Path(self.cache_dir) if self.cache_dir is not None else utils.get_local_cache_dir()
        entry = cache_dir / f"{stem}.{config_hash}{extension}"
        if entry.is_file():
            logger.debug("Static kernel cache hit (config hash %s): %s", config_hash, entry)
            return entry

        # Build in a short temp dir (SPICE's 80-character path limit applies
        # to the output path too), then move into the cache.
        from . import path_utils

        build_dir = Path(tempfile.mkdtemp(prefix="curryer_", dir=path_utils.get_short_temp_dir()))
        try:
            output_kernel = build_dir / f"{stem}{extension}"
            creator = create.KernelCreator(overwrite=True)
            creator.write_from_json(
                config_path,
                output_kernel=output_kernel,
                overrides={"leapsecond_kernel": str(leapsecond_kernel)},
            )
            entry.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(output_kernel), entry)
        finally:
            shutil.rmtree(build_dir, ignore_errors=True)
        logger.debug("Built static kernel (config hash %s): %s", config_hash, entry)
        return entry

    def load_static_kernels(self) -> None:
        """Generate and furnish the static mission kernels.

        Ensures the NAIF tier is loaded first (leapseconds are required for
        kernel generation), builds each config in `static_config_paths`
        through :class:`curryer.kernels.create.KernelCreator` — reusing
        cached binaries keyed on config content — and furnishes the
        metakernel's kernels (when `metakernel_path` is set) followed by the
        generated kernels. Idempotent: repeat calls are no-ops.
        """
        if self._static_kernel_files is not None:
            logger.debug("Static kernels already loaded, skipping")
            return

        # Consistent initialization contract for cache-hit and rebuild paths.
        self.load_naif_kernels()
        leapsecond_kernel = self._naif_kernel_files[0]

        # Construct the metakernel before building: construction applies its
        # name/ID mappings (boddef), which the static configs may rely on to
        # resolve body names during kernel generation.
        mkrn = None
        if self.metakernel_path is not None:
            from .. import meta

            mkrn = meta.MetaKernel.from_json(
                self.metakernel_path,
                relative=True,
                mission_dir=self.mission_dir,
                sds_dir=self.generic_kernel_dir,
            )

        built = [self._build_static_kernel(config_path, leapsecond_kernel) for config_path in self.static_config_paths]

        to_furnish = []
        if mkrn is not None:
            to_furnish.extend(mkrn.sds_kernels)
            to_furnish.extend(mkrn.mission_kernels)
        to_furnish.extend(built)

        if to_furnish:
            self.furnish(to_furnish)
        self._static_kernel_files = tuple(str(fn) for fn in to_furnish)
        logger.info("Loaded %d static kernels (%d generated)", len(to_furnish), len(built))

    def _resolve_dynamic_sources(self, sources) -> list:
        """Resolve dynamic kernel sources to local files, preserving order.

        A lone directory expands to its kernel files sorted by name. Every
        other input is an ordered sequence of sources: remote ones resolve
        through the kernel cache, local files that exist are used where they
        sit, and anything else falls through to the cache, so a warm cache
        serves a manifest with no network.
        """
        # `cache.is_remote` also catches a lone cloud path object (e.g.
        # cloudpathlib's S3Path), which is not a `pathlib.Path` subclass and
        # would otherwise fall through to the sequence branch.
        if isinstance(sources, str | Path) or cache.is_remote(sources):
            local = None if cache.is_remote(sources) else Path(sources).expanduser()
            if local is not None and local.is_dir():
                return _expand_kernel_directory(local)
            sources = [sources]

        resolved = []
        for source in sources:
            local = None if cache.is_remote(source) else Path(source).expanduser()
            if local is not None and local.is_dir():
                raise ValueError(
                    "Dynamic kernel sources must be files or remote specifiers, not directories:"
                    f" {source}. Pass a directory on its own to expand it in sorted order."
                )
            if local is not None and local.is_file():
                resolved.append(local)
            else:
                resolved.append(cache.fetch(source, cache_dir=self.cache_dir))

        if not resolved:
            raise ValueError("No dynamic kernel sources given")
        return resolved

    def load_dynamic_kernels(self, sources, load_base_tiers: bool = True) -> None:
        """Furnish per-granule dynamic kernels from ordered sources.

        Parameters
        ----------
        sources : str or pathlib.Path or iterable
            Kernel sources in furnish order: local paths, ``s3://`` URIs, or
            ``http(s)://`` URLs, typically in manifest order. A single
            directory is expanded to the kernel files directly inside it,
            sorted by name; a directory nested inside a sequence is rejected,
            since it would make the manifest order ambiguous.
        load_base_tiers : bool, optional
            Load the NAIF and static tiers first, so dynamic kernels furnish on
            top of them. Default=True; set False to furnish dynamic kernels on
            their own.

        Raises
        ------
        ValueError
            If `sources` is empty, or an entry in a sequence is a directory.
        FileNotFoundError
            If a directory holds no recognized kernel files, or a source is
            neither reachable nor cached.

        Notes
        -----
        Remote sources resolve through the kernel cache; existing local files
        are furnished where they sit, so per-granule kernels are neither copied
        nor made to compete for a single basename-keyed cache entry. Cached
        entries never expire here — granule kernels are write-once products
        under unique names, so revalidating each one would cost a request per
        granule and change nothing.

        Sources this manager already furnished dynamically are skipped, making
        a repeated manifest a no-op. SPICE resolves overlapping data in favor
        of the last kernel loaded, so call :meth:`unload_dynamic` first when a
        manifest's ordering has to hold exactly.
        """
        if load_base_tiers:
            self.load_static_kernels()

        resolved = self._resolve_dynamic_sources(sources)
        already = self._dynamic_kernel_files or ()
        new_kernels = [fn for fn in resolved if str(fn) not in already]
        if not new_kernels:
            logger.debug("Dynamic kernels already loaded, skipping")
            return

        self.furnish(new_kernels)
        self._dynamic_kernel_files = already + tuple(str(fn) for fn in new_kernels)
        logger.info("Loaded %d dynamic kernels", len(new_kernels))

    def unload_dynamic(self) -> None:
        """Unload this manager's dynamic kernels, leaving the base tiers loaded.

        Unloads in reverse furnish order, so the next granule pays only for its
        own kernels instead of accumulating every earlier granule's.

        The text-kernel caveat on :meth:`unload` applies here too: dynamic
        kernels are normally binary SPK/CK, but unloading a text one clears the
        kernel pool and re-furnishes the remaining text kernels.
        """
        if not self._dynamic_kernel_files:
            return
        for kernel in reversed(self._dynamic_kernel_files):
            self._loaded_kernels.unload(kernel)
        logger.debug("Unloaded %d dynamic kernels", len(self._dynamic_kernel_files))
        self._dynamic_kernel_files = None

    def _coverage_scope(self) -> list:
        """This manager's furnished kernels that carry time coverage.

        Filtering by the pool's own kernel types keeps the text kernels (LSK,
        FK, text PCK) out of a coverage query, which would otherwise reject
        each one with a warning.
        """
        mine = set(self.loaded)
        return [rec.file for rec in ext.loaded_kernels(coverage.COVERAGE_KERNEL_TYPES) if rec.file in mine]

    def ensure_furnished(self, targets=None, start: int | None = None, stop: int | None = None) -> None:
        """Verify this manager's kernels are furnished, and optionally covered.

        Parameters
        ----------
        targets : int or str or Body or Frame or iterable, optional
            Objects that must be covered by this manager's kernels. Default:
            check the furnish state only.
        start, stop : int, optional
            Requested window in uGPS. Given alongside `targets`, every target
            must be covered across the whole window; omitted, each target need
            only have coverage somewhere.

        Raises
        ------
        RuntimeError
            If this manager has furnished nothing, or a kernel it furnished is
            no longer in the SPICE kernel pool.
        ValueError
            If a window is given without targets, only one of `start`/`stop`
            is given, or the targets are not covered as required.

        Notes
        -----
        Scoped to this manager's own kernels: kernels furnished by other
        in-process SPICE users are neither required here nor reported as a
        problem. Ask :meth:`describe_loaded` for those.
        """
        if targets is None and (start is not None or stop is not None):
            raise ValueError("A coverage window needs `targets` to check it against")
        if (start is None) != (stop is None):
            raise ValueError("Give both `start` and `stop` (ugps), or neither")

        mine = self.loaded
        if not mine:
            raise RuntimeError(
                "This manager has furnished no kernels; load a tier first (load_naif_kernels,"
                " load_static_kernels, or load_dynamic_kernels)."
            )

        pool = {rec.file for rec in ext.loaded_kernels()}
        if missing := [fn for fn in mine if fn not in pool]:
            raise RuntimeError(
                f"{len(missing)} of this manager's {len(mine)} kernels are no longer furnished:"
                f" {missing}. Another SPICE user in this process most likely cleared the kernel"
                " pool; reload the affected tier."
            )

        if targets is None:
            return

        targets = _as_targets(targets)
        scope = self._coverage_scope()
        if start is None:
            if not coverage.valid_window(targets, kernels=scope):
                raise ValueError(f"No window covers every target at once: {[str(target) for target in targets]}")
            return
        coverage.coverage_gaps(targets, start, stop, kernels=scope, error=True)

    def describe_loaded(self, targets=None, include_extras: bool = False) -> FurnishReport:
        """Report this manager's furnish state as a diagnostic.

        Parameters
        ----------
        targets : int or str or Body or Frame or iterable, optional
            Objects to resolve coverage windows for. Default: skip coverage,
            which would otherwise read every furnished kernel.
        include_extras : bool, optional
            Also report furnished kernels this manager did not load. Off by
            default — sharing the process with another SPICE user is normal,
            so extras are a question to ask, not a condition to flag.
            Default=False.

        Returns
        -------
        FurnishReport
            Per-tier kernels, anything missing from the pool, optionally the
            extras, and optionally per-target coverage.

        See Also
        --------
        ensure_furnished : Raise on the same conditions instead of reporting.
        """
        pool = {rec.file for rec in ext.loaded_kernels()}
        mine = self.loaded

        windows = ()
        if targets is not None:
            scope = self._coverage_scope()
            windows = tuple(coverage.object_coverage(target, kernels=scope) for target in _as_targets(targets))

        return FurnishReport(
            naif=self._naif_kernel_files or (),
            static=self._static_kernel_files or (),
            dynamic=self._dynamic_kernel_files or (),
            missing=tuple(fn for fn in mine if fn not in pool),
            extras=tuple(sorted(pool.difference(mine))) if include_extras else (),
            coverage=windows,
        )
