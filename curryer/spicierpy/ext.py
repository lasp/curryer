"""Extensions to SPICE and the wrapper SpiceyPy.

@author: Brandon Stone
"""

import enum
import logging
import os
import shutil
import typing
from pathlib import Path

import numpy as np
import pandas as pd
import spiceypy
from spiceypy.utils.exceptions import SpiceyError

from .. import spicetime
from ..utils import capture_subprocess
from . import vectorized
from .obj import Body, Frame, Instrument

logger = logging.getLogger(__name__)


class load_kernel:
    """SPICE Kernel Context Manager."""

    def __init__(self, kernels):
        """SPICE Kernel Context Manager

        Parameters
        ----------
        kernels : str or iter of str or dict
            Kernel file(s) to load.

        Examples
        --------
        >>> kernel_fn = './kernels/tcte/tcte_meta_v01.tm'
        >>> with load_kernel(kernel_fn):
        >>>     print('Earth frame: %s' % center2frame('earth'))
        Earth's frame: ITRF93

        Notes
        -----
        - [Dev] See "contextlib.ContextDecorator" for python 3.2+

        """
        # TODO: Should this be a "set"? What happens if you load the same kernel twice and unload once?
        self._loaded = []
        self._iter_load(kernels)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.unload(clear=True)

    def __del__(self):
        self.unload(clear=True)

    @property
    def loaded(self):
        """List of kernels that have been loaded."""
        return self._loaded

    def _iter_load(self, kernels):
        """Load multiple kernels."""
        if isinstance(kernels, str | Path):
            self.load(str(kernels))
        elif isinstance(kernels, list | tuple):
            for k in kernels:
                self._iter_load(k)
        elif hasattr(kernels, "keys"):
            if "meta" in kernels:
                self._iter_load(kernels["meta"])
            for k in kernels:
                if k != "meta":
                    self._iter_load(kernels[k])
        else:
            raise ValueError(f"Invalid `kernels`: {kernels!r}")

    def load(self, kernel):
        """Load a kernel file."""
        logger.debug("Loading kernel: %r", kernel)
        spiceypy.furnsh(kernel)
        self._loaded.append(kernel)

    def unload(self, kernel=None, clear=False):
        """Unload a kernel file."""
        if clear:
            # spiceypy.kclear()
            # self._loaded.clear()
            for k in reversed(self.loaded):
                self.unload(k)
        elif isinstance(kernel, str):
            logger.debug("Unloading kernel: %r", kernel)
            spiceypy.unload(kernel)
            self._loaded.remove(kernel)
        else:
            raise ValueError("Must specify `kernel` (str) or `all`=True.")


class KernelType(str, enum.Enum):
    """SPICE kernel-pool type categories, as used by ``ktotal`` / ``kdata``.

    These are the pool's load-time categories, not file formats: SPICE
    collapses every text kernel (LSK, FK, IK, SCLK, text PCK, meta-kernel
    contents, ...) into ``TEXT``, so a text PCK is reported as ``TEXT``,
    never ``PCK``. ``PCK`` matches only binary PCKs.

    Members are plain strings (``KernelType.SPK == "SPK"``) and may be passed
    anywhere SPICE expects a kind string.
    """

    SPK = "SPK"
    CK = "CK"
    PCK = "PCK"
    DSK = "DSK"
    EK = "EK"
    TEXT = "TEXT"
    META = "META"
    ALL = "ALL"


class LoadedKernel(typing.NamedTuple):
    """A kernel currently furnished in the SPICE kernel pool.

    Attributes
    ----------
    file : str
        Kernel file path, as it was furnished.
    ktype : str
        SPICE kernel type (e.g. ``"SPK"``, ``"CK"``, ``"PCK"``, ``"TEXT"``, ``"META"``).
    source : str
        Name of the source file that furnished this kernel (e.g. a meta-kernel),
        or an empty string if it was furnished directly.
    handle : int
        SPICE integer handle for binary kernels; 0 for text kernels.
    """

    file: str
    ktype: str
    source: str
    handle: int


def loaded_kernels(
    kind: str | KernelType | typing.Iterable[str | KernelType] = KernelType.ALL,
) -> list[LoadedKernel]:
    """List the kernels currently furnished in the SPICE kernel pool.

    Queries the kernel pool itself (``ktotal`` / ``kdata``), so the result reflects
    every furnished kernel regardless of which component loaded it — unlike
    :attr:`load_kernel.loaded`, which tracks only the kernels loaded through that
    handle. Useful for verifying furnish state and for pool-wide diagnostics.

    Parameters
    ----------
    kind : str or KernelType or iterable of them, optional
        Kernel kind filter: one or more :class:`KernelType` values (or their
        string equivalents), or a space-delimited combination string. Note
        that all text kernels report as ``TEXT`` (see :class:`KernelType`).
        Default=``KernelType.ALL``.

    Returns
    -------
    list of LoadedKernel
        One record per furnished kernel, in load order.

    """
    if not isinstance(kind, str):
        kind = " ".join(kind)
    records = []
    for which in range(spiceypy.ktotal(kind)):
        # Slice guards against the 5-tuple (extra `found` flag) that kdata
        # returns when spiceypy's `catch_false_founds` config is disabled.
        file, ktype, source, handle = spiceypy.kdata(which, kind)[:4]
        records.append(LoadedKernel(file=file, ktype=ktype, source=source, handle=handle))
    return records


def object_frame(obj_name, as_id=False):
    """Retrieve frame name/id associated with an object name or id.

    Parameters
    ----------
    obj_name : str or int
        Object name or id to get the frame for.
    as_id : bool, default=False
        If True, change return to be the frame id instead of the name.

    Returns
    -------
    frame_name : str or int
        Associated frame name, or id if `as_id=True`.

    """
    if isinstance(obj_name, int):
        obj_name = spiceypy.bodc2n(obj_name)
    return spiceypy.cnmfrm(obj_name)[not as_id]


def frame_class_id(frame: str | Body | Frame) -> int:
    """Resolve a frame reference to the frame class ID used by binary PCKs.

    Binary-PCK data (e.g. high-precision Earth orientation, lunar libration)
    is keyed on the frame *class* ID (e.g. 3000 for ITRF93, 31006 for
    MOON_PA_DE421), not the frame ID (13000, 31000). Class-4 (fixed-offset,
    "TK") frames that alias another frame — e.g. ``MOON_PA``, which aliases
    ``MOON_PA_DE421`` — are followed to the frame they alias. Non-built-in
    definitions require their frame kernel (FK) to be loaded.

    Parameters
    ----------
    frame : str or Body or Frame
        Frame name or object. Body objects (or body names) resolve via the
        body's associated frame (e.g. ``"MOON"`` -> ``MOON_PA`` -> 31006).

    Returns
    -------
    int
        Frame class ID, as used by `pckcov` / `pckfrm`.

    Raises
    ------
    ValueError
        If the reference does not resolve to a defined frame, or the frame
        (after following aliases) is not a class-2 (PCK) frame.

    """
    if isinstance(frame, Body):
        frame_id = spiceypy.cidfrm(frame.id)[0]
    elif isinstance(frame, Frame):
        frame_id = frame.id
    elif isinstance(frame, str):
        frame_id = spiceypy.namfrm(frame)
        if frame_id == 0:
            # Not a frame name; fall back to a body name's associated frame.
            try:
                frame_id = spiceypy.cidfrm(Body(frame).id)[0]
            except SpiceyError as err:
                raise ValueError(f"Unable to resolve {frame!r} to a frame or body; is its kernel loaded?") from err
    else:
        raise TypeError(f"Expected a frame name or Body/Frame object; got: {frame!r}")
    if not isinstance(frame_id, int):
        # Frame objects carry the name through when no loaded FK defines it.
        raise ValueError(f"Frame {frame!r} is not defined; load its frame kernel (FK) first.")

    seen = {frame_id}
    _, frclss, clssid = spiceypy.frinfo(frame_id)
    while frclss == 4:
        # Fixed-offset (TK) frames alias another frame; follow the chain.
        frame_id = int(spiceypy.tkfram(frame_id)[1])
        if frame_id in seen:
            raise ValueError(f"Circular TK-frame alias chain involving frame ID {frame_id}")
        seen.add(frame_id)
        _, frclss, clssid = spiceypy.frinfo(frame_id)
    if frclss != 2:
        name = spiceypy.frmnam(frame_id) or frame_id
        raise ValueError(
            f"Frame {name!r} (ID {frame_id}) is a class-{frclss} frame; binary-PCK data is keyed on"
            f" class-2 (PCK) frames such as ITRF93 or MOON_PA_DE421."
        )
    return int(clssid)


def kernel_coverage(
    filename: str | Path,
    body: int | str | Body | Frame,
    as_segments: bool = False,
    to_fmt: str = "ugps",
) -> np.ndarray:
    """Determine the coverage window for an entire kernel file.

    Parameters
    ----------
    filename : str or Path
        SPICE kernel file.
    body : int or str or Body or Frame
        NAIF body code or name to check coverage of. A string is assumed to be
        a body name, while an int is assumed to be a body code.
        Note: Using a body name requires that the body definition is loaded
        into memory; integer codes will work regardless.
        For binary PCK kernels, coverage is keyed on the frame *class* ID
        (e.g., 3000 for the ITRF93 Earth-orientation kernels); pass the class
        ID as an integer, or a frame/body name or `Frame`/`Body` object to
        resolve it (see `frame_class_id`; requires the frame definitions to
        be loaded).
    as_segments : bool
        Option to return the coverage of each segment.
    to_fmt : str, optional
        Datetime format for the returned times. Default='ugps'.

    Returns
    -------
    tuple of two int or float or str
        Start and stop coverage times in `to_fmt` or GPS microseconds.

    Notes
    -----
    Kernel dependencies of `filename` should be loaded prior to the function
    call (i.e., the spacecraft clock kernel (SCLK) for an attitude kernel
    (CK)).

    """
    # Determine the kernel architecture and type (returns uppercase).
    filename = str(filename)
    arch, ktype = spiceypy.getfat(filename)

    # TODO: Switch to using objs for `body`.

    # Ephemeris kernel.
    if ktype == "SPK":
        if isinstance(body, Frame):
            body = body.body
        elif not isinstance(body, Body):
            body = Body(body)
        window = spiceypy.spkcov(
            filename,
            idcode=body.id,
            # cover=window
        )

    # Attitude (orientation, pointing) kernel.
    elif ktype == "CK":
        if isinstance(body, Body):
            body = body.frame
        elif not isinstance(body, Frame):
            body = Frame(body)
        window = spiceypy.ckcov(filename, idcode=body.id, needav=False, level="SEGMENT", tol=0, timsys="TDB")

    # Orientation (binary PCK) kernel, e.g. Earth-orientation / ITRF93.
    elif ktype == "PCK":
        # Text PCKs (arch "KPL") carry constants, not time coverage.
        if arch != "DAF":
            raise NotImplementedError(f"Text PCK kernels carry constants, not time coverage: {filename!r}")
        # Ints are taken as the frame class ID itself; everything else
        # resolves through the frame system, following TK aliases (MOON_PA).
        idcode = body if isinstance(body, int) else frame_class_id(body)
        window = spiceypy.pckcov(filename, idcode=idcode)

    # Invalid kernel types (i.e., no related "coverage" function).
    else:
        raise ValueError(f"Unknown or unexpected kernel type: {ktype!r} from {filename!r}")

    # Option to do the overall range.
    window = tuple(window)
    if not as_segments and len(window) > 2:
        window = (window[0], window[-1])

    # Return times in uGPS.
    if len(window) == 0:
        contains_ids = "UNKNOWN"
        try:
            contains_ids = kernel_objects(filename, as_id=True)
            if contains_ids:
                contains_ids = ", ".join(str(val) for val in contains_ids)
        finally:
            raise ValueError(
                f"No data for body [{body}] was found in the kernel containing IDs=[{contains_ids}],"
                f" type=[{ktype}], file: {filename!r}"
            )
    return spicetime.adapt(window, "et", to_fmt)


def kernel_objects(filename: str | Path, as_id: bool = False) -> tuple[Body | Frame | int, ...]:
    """Determine what objects (names or codes) are within a kernel file.

    Parameters
    ----------
    filename : str or Path
        SPICE kernel file.
    as_id : bool, optional
        If False (default) return the NAIF body names, otherwise return the
        body codes.
        Note: Using a body name requires that the body definition is loaded
        into memory; integer codes will work regardless.

    Returns
    -------
    tuple of str or tuple of ints
        Collection of NAIF body names (default) or codes found within the
        kernel file (`filename`). Binary PCK kernels contain frame *class*
        IDs, which have no name lookup and require `as_id=True`.

    """
    # Determine the kernel architecture and type (returns uppercase).
    filename = str(filename)
    arch, ktype = spiceypy.getfat(filename)

    # Ephemeris kernel.
    if ktype == "SPK":
        objs = tuple(spiceypy.spkobj(filename))
        if not as_id:
            objs = tuple(Body(v) for v in objs)

    # Attitude (orientation, pointing) kernel.
    elif ktype == "CK":
        objs = tuple(spiceypy.ckobj(filename))
        if not as_id:
            objs = tuple(Frame(v) for v in objs)

    # Orientation (binary PCK) kernel: contains frame *class* IDs (e.g., 3000
    # for ITRF93), which have no generic name lookup in SPICE.
    elif ktype == "PCK":
        # Text PCKs (arch "KPL") carry constants, not object/frame segments.
        if arch != "DAF":
            raise NotImplementedError(f"Text PCK kernels carry constants, not object segments: {filename!r}")
        if not as_id:
            raise NotImplementedError("Binary-PCK frame class IDs have no name lookup; use `as_id=True`.")
        ids_cell = spiceypy.support_types.SPICEINT_CELL(1000)
        spiceypy.pckfrm(filename, ids_cell)
        objs = tuple(int(ids_cell[i]) for i in range(spiceypy.card(ids_cell)))

    # Valid, but unsupported kernel types.
    elif ktype in ["DSK"]:
        raise NotImplementedError(f"For kernel type: {ktype!r}")

    # Invalid kernel types (i.e., no related "obj code" function).
    else:
        raise ValueError(f"Unknown or unexpected kernel type: {ktype!r} from {filename!r}")
    return objs


def infer_ids(spacecraft_name, spacecraft_id, instruments=None, from_dsn=False, from_norad=False):
    """Infer NAIF IDs based on the spacecraft ID.

    Useful when planning out the necessary IDs; not meant to reverse existing
    IDs since the following rules are not strictly enforced.

    Parameters
    ----------
    spacecraft_name : str
        Spacecraft or mission name.
    spacecraft_id : int
        Spacecraft ID; all other IDs are based on this.
        NOTE: It should be a negative number, unless `from_dsn` or `from_norad`
        is used.
    instruments : str or list of str, optional
        One or more instrument names to create IDs for.
    from_dsn : bool, optional
        Option to interpret `spacecraft_id` as a JPL Deep Space Network (DSN)
        ID. It will be converted to a SPICE-like spacecraft ID using the
        standard convention.
    from_norad : bool, optional
        Option to interpret `spacecraft_id` as a NORAD tracking ID. It will be
        converted to a SPICE-like spacecraft ID using the standard convention.

    Returns
    -------
    collections.dict
        Collection of the mission name and IDs (spacecraft, clock, ephemeris,
        attitude), and instrument names and IDs.

    """
    # TODO: Remove this now that there is the obj module?
    if isinstance(instruments, str):
        instruments = [instruments]
    elif instruments is None:
        instruments = []

    # Spacecraft ID.
    #   Should generally be a negative number.
    if from_dsn:
        spacecraft_id = spacecraft_id * -1
    elif from_norad:
        spacecraft_id = -100000 - spacecraft_id

    # Spacecraft clock ID.
    #   Typically the same as the SC ID.
    clock_id = spacecraft_id

    # Ephemeris ID.
    #   Always the spacecraft ID.
    ephemeris_id = spacecraft_id

    # Attitude ID (c-kernel ID; platform ID).
    #   Typically `SC ID * 1000`. Some methods will fail when assuming that and
    #   there is a remainder. Can think of this a s the zero-ith instrument.
    attitude_id = spacecraft_id * 1000

    # Instrument IDs.
    #   Typically `SC ID * 1000 - ordinal number`, starting at ordinal 1.
    instrument_ids = []
    for i, instrument_name in enumerate(instruments, 1):
        instrument_ids.append((instrument_name, spacecraft_id * 1000 - i))

    return dict(
        [
            ("mission", spacecraft_name),
            ("spacecraft", spacecraft_id),
            ("clock", clock_id),
            ("ephemeris", ephemeris_id),
            ("attitude", attitude_id),
            ("instruments", dict(instrument_ids)),
        ]
    )


def instrument_boresight(instrument, n_vectors=16, norm=False):
    """Retrieve an instrument's boresight vector from the kernel pool.

    Parameters
    ----------
    instrument : str or int or sds_spice.spicierypy.obj.Instrument
        The instrument ID, name or object to retrieve the boresight of.
    n_vectors : int, optional
        Maximum number of field-of-view boundary vectors. Default=16.
    norm : bool, optional
        Option to return normalized vectors. Default=False

    Returns
    -------
    numpy.ndarray

    """
    instrument = Instrument(instrument)
    _, _, boresight_vector, _, _ = spiceypy.getfov(instrument.id, n_vectors, 80, 80)
    if norm:
        boresight_vector /= np.linalg.norm(boresight_vector, axis=boresight_vector.ndim == 2)
    return boresight_vector


class InstrumentFov(typing.NamedTuple):
    """An instrument's field-of-view definition, as declared in its instrument kernel (IK)."""

    shape: str
    frame: str
    boresight: np.ndarray
    bounds: np.ndarray
    ref_vector: np.ndarray | None = None

    def half_angle(self, degrees=False) -> float:
        """Half angle of the cone about the boresight that contains the field of view.

        Parameters
        ----------
        degrees : bool, optional
            If True, returns degrees, otherwise (default) radians.

        Returns
        -------
        float
            Angle from the boresight to the outermost FOV boundary vector. Exact for
            a "CIRCLE" FOV; for the other shapes this is the circumscribing cone, so
            it never understates the field of view.

        """
        boresight_uvec = self.boresight / np.linalg.norm(self.boresight)
        bounds_uvec = self.bounds / np.linalg.norm(self.bounds, axis=-1, keepdims=True)
        along = bounds_uvec @ boresight_uvec
        across = np.linalg.norm(np.cross(bounds_uvec, boresight_uvec), axis=-1)
        angle = float(np.arctan2(across, along).max())
        return np.rad2deg(angle) if degrees else angle


def instrument_fov(instrument, max_bounds=16):
    """Retrieve an instrument's field-of-view definition from the kernel pool.

    Parameters
    ----------
    instrument : str or int or spicierpy.obj.Instrument
        The instrument ID, name or object to retrieve the FOV of.
    max_bounds : int, optional
        Maximum number of FOV boundary vectors to read. Default=16

    Returns
    -------
    InstrumentFov
        The FOV shape, the name of the frame the boresight and boundary vectors are
        defined in, the boresight vector, the boundary vectors [N, 3], and the FOV
        reference vector if the IK declares one (`None` otherwise).

    Notes
    -----
    Unlike `instrument_boresight`, this keeps the FOV frame and boundary vectors that
    `getfov` returns alongside the boresight. The frame matters because an IK may
    define the FOV in a frame other than the instrument's own, and expressing a target
    direction in the FOV frame is what makes it directly comparable to the boresight.

    `getfov` does not return `INS<id>_FOV_REF_VECTOR`, so it is read from the pool
    separately. It is a standard NAIF instrument-kernel keyword, required by the "ANGLES"
    `FOV_CLASS_SPEC` alongside `FOV_REF_ANGLE` and `FOV_ANGLE_UNITS` -- an ANGLES FOV
    missing it makes `getfov` signal `SPICE(REFVECTORMISSING)`. The "CORNERS" spec defines
    no such vector, so those FOVs give `None`. It is the IK's own answer to which direction
    cross-boresight angles are measured from, which
    `curryer.compute.spatial.boresight_offset_angles` otherwise has to assume.

    """
    instrument = Instrument(instrument)
    shape, frame_name, boresight, n_bounds, bounds = spiceypy.getfov(instrument.id, max_bounds, 80, 80)
    ref_keyword = f"INS{instrument.id}_FOV_REF_VECTOR"
    ref_vector = np.asarray(spiceypy.gdpool(ref_keyword, 0, 3), dtype=float) if spiceypy.expool(ref_keyword) else None
    return InstrumentFov(
        shape=shape,
        frame=frame_name,
        boresight=np.asarray(boresight, dtype=float),
        bounds=np.atleast_2d(np.asarray(bounds, dtype=float))[:n_bounds],
        ref_vector=ref_vector,
    )


def brief(kernel_file, bin_=None):
    """Brief summary of a kernel file."""
    if bin_ is None:
        bin_ = shutil.which("brief")
        if bin_ is None:
            raise FileNotFoundError('Unable to find executable "brief" in system PATH.')
    cmd = [bin_, os.path.realpath(kernel_file)]
    return capture_subprocess(cmd, capture_output=True)


def spice_error_to_val(err_value=None, err_flag=None, pass_flag=None, disable=False):
    """Wrapper to catch spice errors and convert them to non-error values.

    Parameters
    ----------
    err_value : any
        Value to return when a SPICE error is encountered (e.g. nans).
    err_flag : any
        Value to return with the `err_value` to indicate that an error had
        occurred. Can be a callable, excepting the error object.
    pass_flag : any
        Value to return with the function's return to indicate that no error had
        occurred. Can be a callable, excepting the output value.
    disable : bool
        Option to disable to the error handling.

    Returns
    -------
    any
        Return from the wrapped function if no error was encountered, otherwise
        the err_value.
    any
        Flag indicating if an error occurred (`err_flag`) or not (`pass_flag`).

    """
    is_err_lookup = callable(err_flag)
    is_pass_lookup = callable(pass_flag)

    def wrapped_func(func):
        def wrapped_call(*args, **kwargs):
            try:
                out_value = func(*args, **kwargs)
                out_flag = pass_flag(out_value) if is_pass_lookup else pass_flag

            except SpiceyError as err:
                if disable:
                    raise

                out_value = err_value
                out_flag = err_flag(err) if is_err_lookup else err_flag

            return out_value, out_flag

        return wrapped_call

    return wrapped_func


SPICE_ERROR_COVERAGE = "coverage"
SPICE_ERROR_MISSING_KERNEL = "missing_kernel"
SPICE_ERROR_BAD_TIME = "bad_time"
SPICE_ERROR_OTHER = "other"


class SpiceErrorInfo(typing.NamedTuple):
    """A ``SpiceyError`` reduced to a user-facing cause.

    Attributes
    ----------
    category : str
        One of :data:`SPICE_ERROR_COVERAGE`, :data:`SPICE_ERROR_MISSING_KERNEL`,
        :data:`SPICE_ERROR_BAD_TIME`, or :data:`SPICE_ERROR_OTHER`.
    short : str
        The NAIF short message (e.g. ``"SPICE(NOFRAMECONNECT)"``), or ``"SPICE(UNKNOWN)"``
        if the exception carried none.
    summary : str
        One-line, non-technical description of the likely cause.
    detail : str
        The NAIF long message, if any -- the specifics behind ``summary``.
    routine : str
        The SPICE call chain that failed (e.g. ``"pxform_c --> PXFORM"``).
    """

    category: str
    short: str
    summary: str
    detail: str
    routine: str


# NAIF short-message token (the name inside ``SPICE(...)``) -> operational cause. Not
# exhaustive: the tokens a bad time / uncovered epoch / unloaded kernel most commonly raise.
# Anything unmapped falls through to SPICE_ERROR_OTHER.
_SPICE_ERROR_CATEGORIES = {
    "NOFRAMECONNECT": SPICE_ERROR_COVERAGE,
    "SPKINSUFFDATA": SPICE_ERROR_COVERAGE,
    "CKINSUFFDATA": SPICE_ERROR_COVERAGE,
    "NOLOADEDFILES": SPICE_ERROR_MISSING_KERNEL,
    "KERNELVARNOTFOUND": SPICE_ERROR_MISSING_KERNEL,
    "NOSUCHFILE": SPICE_ERROR_MISSING_KERNEL,
    "NOFRAMEDATA": SPICE_ERROR_MISSING_KERNEL,
    "FRAMEDATANOTFOUND": SPICE_ERROR_MISSING_KERNEL,
    "UNPARSEDTIME": SPICE_ERROR_BAD_TIME,
    "INVALIDTIMESTRING": SPICE_ERROR_BAD_TIME,
}

_SPICE_ERROR_SUMMARIES = {
    SPICE_ERROR_COVERAGE: "The requested time or frame is outside the coverage of the loaded SPICE kernels.",
    SPICE_ERROR_MISSING_KERNEL: "A required SPICE kernel or frame definition is not loaded.",
    SPICE_ERROR_BAD_TIME: "SPICE could not parse the requested time.",
    SPICE_ERROR_OTHER: "SPICE reported an error.",
}


def _spice_short_token(short):
    """Inner token of a NAIF short message: ``"SPICE(NOFRAMECONNECT)"`` -> ``"NOFRAMECONNECT"``."""
    token = (short or "").strip()
    if token.startswith("SPICE(") and token.endswith(")"):
        return token[len("SPICE(") : -1]
    return token


def classify_spice_error(err):
    """Reduce a ``SpiceyError`` to a user-facing cause.

    SPICE surfaces failures as verbose, multi-line tracebacks whose actionable content is the
    NAIF short name (``err.short``). This maps that short name to a coarse operational category
    and a one-line summary, so callers can log or raise something a user can act on instead of
    the raw dump. Pairs with :func:`spice_error_to_val` -- pass this (or
    :func:`spice_error_message`) as its ``err_flag``.

    Parameters
    ----------
    err : spiceypy.utils.exceptions.SpiceyError
        The caught SPICE exception.

    Returns
    -------
    SpiceErrorInfo
        The category, short name, summary, long detail, and failing routine.
    """
    short = getattr(err, "short", "") or ""
    category = _SPICE_ERROR_CATEGORIES.get(_spice_short_token(short), SPICE_ERROR_OTHER)
    return SpiceErrorInfo(
        category=category,
        short=short or "SPICE(UNKNOWN)",
        summary=_SPICE_ERROR_SUMMARIES[category],
        detail=(getattr(err, "long", "") or "").strip(),
        routine=(getattr(err, "traceback", "") or "").strip(),
    )


def spice_error_message(err):
    """One-line, user-facing message for a caught ``SpiceyError``.

    Combines the plain-language cause from :func:`classify_spice_error` with the NAIF short
    name and failing routine for traceability, e.g. ``"The requested time or frame is outside
    the coverage of the loaded SPICE kernels. [SPICE(NOFRAMECONNECT) in pxform_c --> PXFORM]"``.

    Parameters
    ----------
    err : spiceypy.utils.exceptions.SpiceyError
        The caught SPICE exception.

    Returns
    -------
    str
        A message suitable for logging or re-raising to a user.
    """
    info = classify_spice_error(err)
    trace = f" in {info.routine}" if info.routine else ""
    return f"{info.summary} [{info.short}{trace}]"


POSITION_COLUMNS = ("x", "y", "z")
VELOCITY_COLUMNS = ("vx", "vy", "vz")


def query_ephemeris(ugps_times, target, observer, ref_frame="J2000", correction=None, velocity=False, allow_nans=False):
    """Query SPICE ephemeris data from pre-loaded kernels.

    Parameters
    ----------
    ugps_times : list of int
        One or more UGPS times to query data for.
    target : str or int or Body
        Name or ID of the target object.
    observer : str or int or Body
        Name or ID of the observing object.
    ref_frame : str or Frame, optional
        Reference frame of the ephemeris data. Default="J2000"
    correction : str, optional
        SPICE correction to apply to the data (e.g., "LT"). Default=None
    velocity : bool, optional
        Query position and velocity. Default is position only. Note that
        velocity requires angular velocity in all connected CK kernels.
    allow_nans : bool, optional
        Allow setting NaNs for times when insufficient SPICE kernel data
        would otherwise raise an exception. Note: Setting this flag
        significantly impacts read performance. Default=False.

    Returns
    -------
    pd.DataFrame

    """
    ref_frame = Frame(ref_frame)
    correction = correction or "NONE"

    if not hasattr(ugps_times, "__iter__"):
        ugps_times = [ugps_times]
    et_times = spicetime.adapt(ugps_times, to="et")

    # Determine if we are reading position or position+velocity.
    #   This matters because if you request velocity, then any reference
    #   frame conversions require angular velcity in the CK kernel.
    if velocity:
        read_ephem = vectorized.spkezr
        default_columns = POSITION_COLUMNS + VELOCITY_COLUMNS

    else:
        read_ephem = vectorized.spkezp
        default_columns = POSITION_COLUMNS
    nan_output = np.array([np.nan for _ in default_columns])

    # Load SPICE mappings.
    target = Body(target)
    observer = Body(observer)

    # Read the data from SPICE kernels.
    #   If time is a scalar, spice returns a 1d array of 6 values.
    #   If time is an iterable, spice returns a 2d array of N,6 values.
    logger.debug(
        "Reading [%i] ephemeris values of [%s], from [%s], in frame [%s], with correction [%s]",
        len(et_times),
        target.name,
        observer.name,
        ref_frame.name,
        correction,
    )

    # Slowly iterate through the times. Catches insufficient data
    #   exceptions and returns NaNs instead.
    if allow_nans:

        def _checked_read_ephem(sample_et):
            """Read ephemeris data; converts insufficient data
            exceptions into NaNs.
            """
            # TODO: Update to use `spice_error_to_val`!
            try:
                sample_arr, _ = read_ephem(target.id, sample_et, ref=ref_frame.name, abcorr=correction, obs=observer.id)
                return sample_arr
            except SpiceyError as e:
                if "SPICE(SPKINSUFFDATA)" in e.short:  # Lacks ephemeris (generally).
                    return nan_output
                if "SPICE(NOFRAMECONNECT)" in e.short:  # Lacks attitude (generally).
                    return nan_output
                if "SPICE(NOTDISJOINT)" in e.short:  # Interp through an invalid ephemeris (generally a gap).
                    return nan_output  # Viewpoint is inside target.
                raise e

        arr = np.array(list(map(_checked_read_ephem, et_times)))

    # Can safely assume no NaNs (much faster).
    else:
        arr, _ = read_ephem(target.id, et_times, ref=ref_frame.name, abcorr=correction, obs=observer.id)

    # Organize the return data into a table.
    if arr.ndim == 1:
        ugps_times = [ugps_times]
        arr = arr[None]

    table = pd.DataFrame(arr, columns=default_columns, index=pd.Index(ugps_times, name="ugps"))
    table.columns.name = f"{target}.{observer}@{ref_frame}"
    return table
