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
import logging
import re
from pathlib import Path

from ..spicierpy import ext
from . import cache, discovery

logger = logging.getLogger(__name__)

EARTH_ORIENTATION_CHOICES = ("none", "predict", "high_precision", "both")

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

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.unload()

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

    def load_static_kernels(self) -> None:
        """Generate and furnish the static mission kernels."""
        raise NotImplementedError("Static tier lands with the KernelCreator orchestration work.")

    def load_dynamic_kernels(self, sources) -> None:
        """Furnish per-granule dynamic kernels from ordered sources."""
        raise NotImplementedError("Dynamic tier lands with the manifest-ordered source work.")

    def ensure_furnished(self) -> None:
        """Verify this manager's kernels are furnished in the SPICE pool."""
        raise NotImplementedError("Furnish verification lands with the diagnostics work.")
