"""Elevation computations and DEM management.

References
----------
GMTED2010
    https://pubs.usgs.gov/of/2011/1073/pdf/of2011-1073.pdf
UNAVCO Geoid Height Calculator
    https://www.unavco.org/software/geodetic-utilities/geoid-height-calculator/geoid-height-calculator.html

@author: Brandon Stone
"""

import logging
import os
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import xarray as xr
from affine import Affine
from pyproj import Transformer
from pyproj.transformer import TransformerGroup

from ..utils import track_performance
from . import constants

logger = logging.getLogger(__name__)

# Unique vertical datums in GMTED2010 (by area):
VDATUMS = {"EGM96", "MSL", "CVGD28", "NGVD29", "WGS 84", "NAVD88", "AHD"}
VDATUM_TO_EPSG = {
    "EGM96": 5773,  # Vert.
    "MSL": 5714,  # Vert.
    "CVGD28": 5713,  # Vert. (Source typo? EPSG says "CGVD28").
    "NGVD29": 7968,  # Vert.
    "WGS 84": 4979,  # 3D.
    "NAVD88": 5703,  # Vert.
    "AHD": 5711,  # Vert.
}


def _wrap_bounds(min_lon, max_lon, half_turn):
    """Wrap padded longitudes while retaining a dateline crossing."""
    if max_lon - min_lon >= 2 * half_turn:
        raise ValueError(f"Longitude bounds [{min_lon}, {max_lon}] span a full turn or more")
    if not -half_turn <= min_lon <= half_turn:
        min_lon = (min_lon + half_turn) % (2 * half_turn) - half_turn
    if not -half_turn <= max_lon <= half_turn:
        max_lon = half_turn - (half_turn - max_lon) % (2 * half_turn)
    return min_lon, max_lon


def dem_tiles(
    names: Iterable[str], min_lon: float, max_lon: float, min_lat: float, max_lat: float, pad: float = 0
) -> set[str]:
    """List available GMTED mean tiles for a region without accessing the filesystem.

    Supply GMTED filenames as returned by a remote listing. Bounds and the
    nonnegative margin are in degrees. Use min_lon > max_lon to cross the
    dateline. As in Elevation, upper bounds are exclusive and the finest
    available resolution wins. Missing tiles are omitted.
    """
    if not np.isfinite(pad) or pad < 0:
        raise ValueError("pad must be finite and nonnegative")
    if not (np.isfinite(min_lon) and np.isfinite(max_lon) and -90 <= min_lat <= max_lat <= 90):
        raise ValueError("Invalid longitude or latitude bounds")
    west, east = _wrap_bounds(min_lon, max_lon, 180)
    if west > east:
        east += 360
    west, east = _wrap_bounds(west - pad, east + pad, 180)
    paths = [Path(name) for name in names]
    if not paths:
        return set()
    tiles = Elevation._select_tiles(
        Elevation._tile_metadata(paths), west, east, max(-90, min_lat - pad), min(90, max_lat + pad)
    )
    return {tile.name for tile in tiles}


class Elevation:
    """High-level class for accessing elevation data from individual files."""

    LON_STEP = 30
    LAT_STEP = 20
    LON_MID = -180 % LON_STEP
    LAT_MID = -90 % LAT_STEP

    def __init__(self, data_dir: str | Path = None, meters=False, degrees=True):
        """Initialize elevation data handling.

        Parameters
        ----------
        data_dir: Path or str, optional
            Directory to scan and load DEM files from. Defaults to the
            environment variable "CURRYER_DATA_DIR" plus "/gmted", if set,
            otherwise the directory relative to the libraries root of
            "data/gmted".
        meters : bool, optional
            Assume in/out x/y/z/alt values are in meters. Default is False.
        degrees : bool, optional
            Assume in/out lon/lat values are in degrees. Default is True

        """
        if data_dir is None:
            data_dir = Path(os.getenv("CURRYER_DATA_DIR", Path(__file__).parents[2] / "data")) / "gmted"
            logger.info("Default elevation data directory: [%s]", data_dir)
        else:
            data_dir = Path(data_dir)
        if not data_dir.is_dir():
            raise NotADirectoryError(f'Missing data directory [{data_dir}]! Use env var "CURRYER_DATA_DIR".')

        self.data_dir = data_dir
        self.meters = meters
        self.degrees = degrees
        self._files = None
        self._metadata = None
        self._cache = {}

        self.check_for_geoid_data()
        self.egm96_to_wgs84 = Transformer.from_crs(
            "EPSG:4326+5773", "EPSG:4979", always_xy=True, only_best=True, allow_ballpark=False
        ).transform

    @staticmethod
    def check_for_geoid_data():
        """Ensure that third-party geoid data is available."""
        # EGM96.
        tg = TransformerGroup("EPSG:4326+5773", "EPSG:4979")
        if len(tg.unavailable_operations):
            # Download extra data layers if missing.
            logger.info("Downloading EGM96 geoid data for pyproj transformer.")
            tg.download_grids(verbose=True)

    def latlon_to_pixel(self, lon: float, lat: float, transform: Affine) -> (int, int):
        """Convert lon/lat to raster row/col indices using the given Affine transform.

        Parameters
        ----------
        lon : float
            Longitude coordinate in degrees.
        lat : float
            Latitude coordinate in degrees.
        transform : affine.Affine
            Affine transformation object for coordinate conversion.

        Returns
        -------
        tuple of int
            Row and column indices (row, col) in the raster.

        Notes
        -----
        This assumes pixel-center coordinates, so we don't need to add 0.5 offset
        since our coordinates already represent pixel centers.
        """
        inv = ~transform
        col, row = inv * (lon, lat)
        return int(row), int(col)

    @staticmethod
    def _get_affine_from_tiff(tif: tifffile.TiffFile) -> Affine:
        """Extract affine transformation from GeoTIFF using tifffile.

        Uses standard GeoTIFF tags ModelPixelScaleTag (33550) and
        ModelTiepointTag (33922) as defined in GeoTIFF Specification v1.0.

        Assumes non-rotated, north-up images. For rotated images using
        ModelTransformationTag (34264), this method will need enhancement.

        Parameters
        ----------
        tif : tifffile.TiffFile
            An open TiffFile object.

        Returns
        -------
        Affine
            The affine transformation matrix.

        Raises
        ------
        ValueError
            If required GeoTIFF tags are missing.

        Notes
        -----
        Standard GeoTIFF structure (from GeoTIFF Specification Section 2.6.1):
        - ModelPixelScale = (ScaleX, ScaleY, ScaleZ) in map units per pixel
        - ModelTiepoint = (I, J, K, X, Y, Z) where pixel (I,J) maps to location (X,Y)
        - Y scale is negative for north-up images (GDAL convention)
        """
        metadata = tif.geotiff_metadata

        # Require standard GeoTIFF tags (fail fast on malformed files)
        if "ModelPixelScale" not in metadata:
            raise ValueError(
                "GeoTIFF missing required ModelPixelScaleTag (33550). "
                "File may not be a valid GeoTIFF or uses alternative transformation method."
            )

        if "ModelTiepoint" not in metadata:
            raise ValueError(
                "GeoTIFF missing required ModelTiepointTag (33922). "
                "File may use ModelTransformationTag (rotated images not currently supported)."
            )

        # ModelPixelScale: (scale_x, scale_y, scale_z)
        scale = metadata["ModelPixelScale"]
        scale_x, scale_y = scale[0], scale[1]

        # ModelTiepoint: (pixel_x, pixel_y, pixel_z, world_x, world_y, world_z)
        # Typically (0, 0, 0, origin_x, origin_y, 0) for simple north-up images
        tiepoint = metadata["ModelTiepoint"]
        origin_x = tiepoint[3]  # World X coordinate
        origin_y = tiepoint[4]  # World Y coordinate

        # Build affine transform for north-up, non-rotated images
        # Y scale is negative because rows increase downward but Y increases northward
        transform = Affine.from_gdal(
            origin_x,  # Top-left X coordinate
            scale_x,  # Pixel width in map units
            0.0,  # Row rotation (0 for north-up)
            origin_y,  # Top-left Y coordinate
            0.0,  # Column rotation (0 for north-up)
            -scale_y,  # Pixel height (negative for north-up)
        )
        return transform

    @staticmethod
    def _get_crs_from_tiff(tif: tifffile.TiffFile) -> int:
        """Extract EPSG code from GeoTIFF using tifffile.

        Uses standard GeoTIFF GeoKeys as defined in GeoTIFF Specification v1.0:
        - ProjectedCSTypeGeoKey (3072): EPSG code for projected coordinate systems
        - GeographicTypeGeoKey (2048): EPSG code for geographic coordinate systems

        Parameters
        ----------
        tif : tifffile.TiffFile
            An open TiffFile object.

        Returns
        -------
        int
            The EPSG code for the coordinate reference system.

        Raises
        ------
        ValueError
            If no valid EPSG code is found in the GeoTIFF metadata.

        Notes
        -----
        tifffile 2025.x parses the GeoKeyDirectoryTag (34735) and converts
        numeric GeoKey IDs to descriptive names for readability. Values may
        be Enum objects (e.g., <GCS.WGS_84: 4326>) requiring .value extraction.

        These GeoKey names are from the official GeoTIFF specification, not
        specific to any test data. They will work with any compliant GeoTIFF file.

        References
        ----------
        GeoTIFF Specification v1.0, Section 6.3.3.1 (Projected CS Keys)
        GeoTIFF Specification v1.0, Section 6.3.2.1 (Geographic CS Keys)
        """
        metadata = tif.geotiff_metadata

        # Try ProjectedCSTypeGeoKey first - for projected CRS (e.g., UTM zones)
        # GeoKey ID 3072 per GeoTIFF spec Section 6.3.3.1
        epsg = metadata.get("ProjectedCSTypeGeoKey")
        if epsg is not None:
            # Handle enum types (e.g., <PCS.WGS_84_UTM_zone_33N: 32633>)
            return int(getattr(epsg, "value", epsg))

        # Fall back to GeographicTypeGeoKey - for geographic CRS (e.g., WGS84)
        # GeoKey ID 2048 per GeoTIFF spec Section 6.3.2.1
        epsg = metadata.get("GeographicTypeGeoKey")
        if epsg is not None:
            # Handle enum types (e.g., <GCS.WGS_84: 4326>)
            return int(getattr(epsg, "value", epsg))

        # If neither found, the file is missing required GeoKeys
        raise ValueError(
            "Could not extract EPSG code from GeoTIFF. "
            "Metadata missing both ProjectedCSTypeGeoKey (3072) and "
            "GeographicTypeGeoKey (2048). File may not be a valid GeoTIFF."
        )

    @track_performance
    def locate_files(self, pattern: str = "*_gmted_*.tif") -> list[Path]:
        """Locate DEM files on the filesystem (cached).

        Parameters
        ----------
        pattern : str, optional
            File name pattern to filter DEM files with.

        Returns
        -------
        list[Path]
            List of found DEM files. Cached after first execution.

        """
        if self._files is None:
            self._files = sorted(self.data_dir.glob(pattern))
        return self._files

    @track_performance
    def describe_files(self) -> pd.DataFrame:
        """Compute the metadata for the available DEM files (cached).

        Returns
        -------
        pd.DataFrame
            Metadata for the individual DEM files. Cached after first execution.

        """
        if self._metadata is not None:
            return self._metadata

        self._metadata = self._tile_metadata(self.locate_files())
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("Generated DEM metadata:\n%s", self._metadata.to_string())
        return self._metadata

    @classmethod
    def _tile_metadata(cls, files: Iterable[Path]) -> pd.DataFrame:
        """Index GMTED paths by lower-left corner, statistic and resolution."""
        regex = re.compile(
            r"(?P<lat0>[0-9]{2})(?P<lat1>[NS])(?P<lon0>[0-9]{3})(?P<lon1>[EW])"
            r"_20101117_gmted_(?P<stat>[a-z]+)(?P<res>[0-9]{3}).tif",
            re.I,
        )
        metadata = []
        for filepath in files:
            match = regex.fullmatch(filepath.name)
            if match is None:
                raise ValueError(f"Invalid file name pattern: {filepath}")

            lat = float(match.group("lat0"))
            if match.group("lat1").upper() == "S":
                lat *= -1

            lon = float(match.group("lon0"))
            if match.group("lon1").upper() == "W":
                lon *= -1

            metadata.append(
                dict(
                    ll_lon=lon,
                    ll_lat=lat,
                    ur_lon=lon + cls.LON_STEP,
                    ur_lat=lat + cls.LAT_STEP,
                    arcsec=float(match.group("res")) / 10,
                    stat=match.group("stat"),
                    name=filepath,
                )
            )

        return pd.DataFrame(metadata).set_index(["ll_lon", "ll_lat", "stat", "arcsec"]).sort_index()

    @track_performance
    def lookup_file(
        self,
        lon: float,
        lat: float,
        arcsec: float = None,
        stat: str = "mea",
        wrap_lon=False,
        degrees: bool | None = None,
    ) -> pd.Series | None:
        """Find the DEM file for a given lon/lat point.

        Parameters
        ----------
        lon : float
            Longitude in degrees or radians, see `degrees`.
        lat : float
            Latitude in degrees or radians, see `degrees`.
        arcsec : float, optional
            Select the DEM resolution. Default is the highest available.
        stat : str, optional
            Select the type of DEM file. Default is "mea" (mean).
        wrap_lon : bool, optional
            Allow longitude values less than -180 and greater than 180,
            wrapping them around the globe (e.g., 190 = -170). Default is False.
        degrees : None or bool, optional
            Assume in/out lon/lat are in degrees. If not specified or None
            (default), uses the instance value of `degrees` (default is True).

        Returns
        -------
        pd.Series or None
            Matching DEM metadata entry or None if no match was found.

        """
        if self._metadata is None:
            self.describe_files()

        if degrees is None:
            degrees = self.degrees
        if not degrees:
            lon = np.rad2deg(lon)
            lat = np.rad2deg(lat)

        # Option to wrap longitudes beyond +/- 180 deg. Don't default to this
        # because the user needs to be aware of the file bounds not numerically
        # overlapping the input lon.
        if wrap_lon:
            if lon < -180:
                lon %= 360
            elif lon >= 180:
                lon %= -360

        # Look up files with a matching lower-left corner.
        try:
            match = self._metadata.loc[
                (
                    np.round(lon - (lon - self.LON_MID) % self.LON_STEP),
                    np.round(lat - (lat - self.LAT_MID) % self.LAT_STEP),
                    stat,
                )
            ]
        except KeyError:
            return

        if match.size == 0:
            return

        # Default to the highest resolution if multiple are available. Assumes
        # the separate file description step sorts by ascending arcsec.
        if arcsec is not None:
            if match.shape[0] == 1:
                return match.iloc[0] if arcsec in match.index else None

            return match.loc[arcsec] if arcsec in match.index else None

        if match.ndim == 1:
            return match
        return match.iloc[0]

    @track_performance
    def load_file(self, filepath: Path) -> xr.DataArray:
        """Load data from a DEM file (cached).

        Parameters
        ----------
        filepath : Path
            Path to the DEM file to load.

        Returns
        -------
        xr.DataArray
            Loaded elevation data. Cached for each unique file path.

        """
        name = filepath.name
        if name not in self._cache:
            logger.info("Reading DEM file: %s", filepath)

            # Use tifffile instead of geotiff
            with tifffile.TiffFile(str(filepath)) as tif:
                array = tif.asarray()
                transform = self._get_affine_from_tiff(tif)
                crs_code = self._get_crs_from_tiff(tif)

            height, width = array.shape

            # Calculate coordinates using pixel centers (matching rioxarray behavior)
            # Pixel centers are at 0.5, 1.5, 2.5, etc. pixel offsets
            x_coords = [transform * (i + 0.5, 0.5) for i in range(width)]
            y_coords = [transform * (0.5, j + 0.5) for j in range(height)]

            # Extract just the x and y coordinates from the tuples
            x_coords = [coord[0] for coord in x_coords]
            y_coords = [coord[1] for coord in y_coords]

            da = xr.DataArray(
                array,
                dims=("y", "x"),
                coords={"x": x_coords, "y": y_coords},
                attrs={
                    "transform": tuple(transform.to_gdal()),
                    "resolution": (transform.a, transform.e),
                    "crs": f"EPSG:{crs_code}",
                    "_FillValue": getattr(array, "fill_value", -32768),
                },
            )
            self._cache[name] = da
        return self._cache[name]

    @track_performance
    def get_geoid_height(
        self, lon: np.ndarray | float, lat: np.ndarray | float, degrees: bool | None = None
    ) -> np.ndarray | float:
        """Query the geoid height for a given lon/lat(s).

        Parameters
        ----------
        lon : np.ndarray or float
            Longitude in degrees or radians, see `degrees`.
        lat : np.ndarray or float
            Latitude in degrees or radians, see `degrees`.
        degrees : None or bool, optional
            Assume in/out lon/lat are in degrees. If not specified or None
            (default), uses the instance value of `degrees` (default is True).

        Returns
        -------
        np.ndarray or float
            Geoid height above the ellipsoid. Default is kilometers unless
            init variable `meters` was True.

        """
        # TODO: Future improvements:
        #   1) Determine if a lesser used geoid needs to be used.
        if degrees is None:
            degrees = self.degrees
        if not degrees:
            lon = np.rad2deg(lon)
            lat = np.rad2deg(lat)
        if np.isscalar(lon):
            _, _, hts = self.egm96_to_wgs84(lon, lat, 0.0)
        else:
            _, _, hts = self.egm96_to_wgs84(lon, lat, np.zeros(len(lon)))
        return hts if self.meters else hts / 1e3

    @track_performance
    def get_dem_height(self, lon: float, lat: float, filepath: Path, degrees: bool | None = None) -> float:
        """Query the DEM height above the geoid for a given lon/lat.

        Parameters
        ----------
        lon : float
            Longitude in degrees or radians, see `degrees`.
        lat : float
            Latitude in degrees or radians, see `degrees`.
        filepath : Path
            DEM file to query data from.
        degrees : None or bool, optional
            Assume in/out lon/lat are in degrees. If not specified or None
            (default), uses the instance value of `degrees` (default is True).

        Returns
        -------
        float
            DEM height above the geoid. Default is kilometers unless
            init variable `meters` was True.

        """
        # TODO: Future improvements:
        #   1) Support arrays of lon/lat (sel returns every combo, not pairs?).
        #   2) Handle fill values now instead of later (`rds._FillValue`)?
        if degrees is None:
            degrees = self.degrees
        if not degrees:
            lon = np.rad2deg(lon)
            lat = np.rad2deg(lat)

        rds = self.load_file(filepath)

        # Get the transform from the cached data
        transform = Affine.from_gdal(*rds.attrs["transform"])

        # Convert lon/lat to pixel coordinates
        row, col = self.latlon_to_pixel(lon, lat, transform)

        # Check bounds
        if row < 0 or row >= rds.shape[0] or col < 0 or col >= rds.shape[1]:
            raise ValueError(f"Coordinates ({lon}, {lat}) fall outside raster bounds")

        # Get the height value directly from the array
        hts = float(rds.values[row, col])

        # Handle fill values
        fill_value = rds.attrs.get("_FillValue", -32768)
        if hts == fill_value:
            raise ValueError(f"No data available at coordinates ({lon}, {lat})")

        return hts if self.meters else hts / 1e3

    @track_performance
    def query(self, lon, lat, orthometric=False):
        """Query the surface (DEM + geoid) height above the ellipsoid a given
        lon/lat.

        Parameters
        ----------
        lon : float
            Longitude in degrees or radians, see init `degrees`.
        lat : float
            Latitude in degrees or radians, see init `degrees`.
        orthometric : bool, optional
            Exclude the geoid height as part of the surface height. Default is
            False.

        Returns
        -------
        float
            Surface (DEM and geoid (unless orthometric=True) height above the
            ellipsoid. Default is kilometers unless init variable `meters` was
            True.

        """
        match = self.lookup_file(lon, lat, stat="mea")
        if match is None:
            raise ValueError(f"Failed to find DEM file for lon=[{lon}], lat=[{lat}], stat=[mea]")

        dem_ht = self.get_dem_height(lon, lat, match["name"])
        if orthometric:
            return dem_ht

        geo_ht = self.get_geoid_height(lon, lat)
        return geo_ht + dem_ht

    def _pad_lonlat(self, lon: float, lat: float, pad: float) -> tuple[float, float, float, float]:
        """Intelligently pad lon/lat values with a meter/kilometer distance."""
        if self.meters:
            pad /= 1e3
        km_per_deg = 2 * np.pi * constants.WGS84_SEMI_MAJOR_AXIS_KM / 360  # At equator.
        pad /= km_per_deg
        if not self.degrees:
            pad = np.deg2rad(pad)

        min_lon = lon - pad
        max_lon = lon + pad
        min_lat = lat - pad
        max_lat = lat + pad
        return min_lon, max_lon, min_lat, max_lat

    def _regional_files(
        self, min_lon: float, max_lon: float, min_lat: float, max_lat: float, allow_empty=False
    ) -> set[Path]:
        """Find all DEM files within a min/max lon/lat region."""
        if not self.degrees:
            min_lon, max_lon, min_lat, max_lat = np.rad2deg((min_lon, max_lon, min_lat, max_lat))

        files = self._select_tiles(self.describe_files(), min_lon, max_lon, min_lat, max_lat)
        if not allow_empty and not files:
            raise ValueError(f"Invalid lon/lat [{min_lon}:{max_lon}, {min_lat}:{max_lat}]. No DEMs intersect region!")

        return files

    @classmethod
    def _select_tiles(cls, metadata, min_lon, max_lon, min_lat, max_lat) -> set[Path]:
        """Select the highest-resolution mean tile in each intersecting cell (degrees)."""
        start_lon = np.round(min_lon - (min_lon - cls.LON_MID) % cls.LON_STEP)
        start_lat = np.round(min_lat - (min_lat - cls.LAT_MID) % cls.LAT_STEP)

        # Special case of wrapping the dateline.
        if min_lon > max_lon:
            stop_lon = 360 + max_lon
        else:
            stop_lon = max_lon

        files = set()
        for lon in np.arange(start_lon, stop_lon, cls.LON_STEP):
            for lat in np.arange(start_lat, max_lat, cls.LAT_STEP):
                key = ((lon + 180) % 360 - 180, lat, "mea")
                if key in metadata.index:
                    files.add(metadata.loc[key].iloc[0]["name"])
        return files

    def _slice_file(
        self,
        rds: xr.DataArray,
        min_lon: float,
        max_lon: float,
        min_lat: float,
        max_lat: float,
        orthometric: bool = False,
        fill_val: float = None,
    ) -> xr.DataArray:
        r"""
        Subset a DEM file by a min/max lon/lat region.

        Parameters
        ----------
        rds : xr.DataArray
            DEM data array with 'x' (longitude) and 'y' (latitude) coordinates.
        min_lon, max_lon : float
            Longitude bounds in degrees (\[-180, 180\]).
        min_lat, max_lat : float
            Latitude bounds in degrees (\[-90, 90\]).
        orthometric : bool, optional
            If True, return orthometric heights (DEM only). If False, return ellipsoid heights (DEM + geoid).
        fill_val : float, optional
            Fill value to check for consistency.

        Returns
        -------
        xr.DataArray
            Subsetted DEM or ellipsoid heights for the region.
        """

        # Use xarray's built-in selection instead of rioxarray
        # Handle edge case that longitude wrapped the international dateline
        if rds["x"].min().item() >= max_lon:
            # Wrap longitude coordinates for dateline crossing
            lon_min = min_lon % 360
            lon_max = 180
            dem_hts = rds.sel(x=slice(lon_min, lon_max), y=slice(max_lat, min_lat))
        elif rds["x"].max().item() < min_lon:
            # Wrap longitude coordinates for dateline crossing
            lon_min = -180
            lon_max = max_lon % -360
            dem_hts = rds.sel(x=slice(lon_min, lon_max), y=slice(max_lat, min_lat))
        else:
            dem_hts = rds.sel(x=slice(min_lon, max_lon), y=slice(max_lat, min_lat))

        # Handle fill-values.
        if fill_val is not None and fill_val != rds.attrs["_FillValue"]:
            raise ValueError(f"DEM files have different fill values! [{fill_val}] != [{rds.attrs['_FillValue']}]")

        dem_hts = dem_hts.where(dem_hts != rds.attrs["_FillValue"], other=0.0)

        if not self.meters:
            dem_hts = dem_hts / 1e3

        if orthometric:
            return dem_hts

        # Compute the geoid heights.
        x = dem_hts["x"].values
        y = dem_hts["y"].values

        xx = np.tile(x, (y.size, 1))
        yy = np.tile(y, (x.size, 1)).T

        geoid_hts = self.get_geoid_height(xx.ravel(), yy.ravel(), degrees=True)
        geoid_hts = geoid_hts.reshape(xx.shape)

        ellps_hts = dem_hts + geoid_hts
        return ellps_hts

    @track_performance
    def local_minmax(self, lon, lat, pad, orthometric=False) -> tuple[float, float]:
        """Compute the elevation min/max around a buffered point.

        Parameters
        ----------
        lon : float
            Longitude in degrees or radians, see init `degrees`.
        lat : float
            Latitude in degrees or radians, see init `degrees`.
        pad : float
            Padding to add to the point, in meters or kilometers, see init
            `meters`.
        orthometric : bool, optional
            Exclude the geoid heights from the result.

        Returns
        -------
        (float, float)
            Min and max elevation around the specified padding point.

        """
        min_lon, max_lon, min_lat, max_lat = self._pad_lonlat(lon, lat, pad)
        files = self._regional_files(min_lon, max_lon, min_lat, max_lat, allow_empty=False)

        ellps_minmax = None
        for filepath in files:
            rds = self.load_file(filepath)
            ellps_hts = self._slice_file(rds, min_lon, max_lon, min_lat, max_lat, orthometric=orthometric)

            local_minmax = (ellps_hts.min(skipna=True).item(), ellps_hts.max(skipna=True).item())

            if ellps_minmax is None:
                ellps_minmax = local_minmax
            else:
                ellps_minmax = (min(ellps_minmax[0], local_minmax[0]), max(ellps_minmax[1], local_minmax[1]))

        return ellps_minmax

    @track_performance
    def local_region(self, min_lon: float, max_lon: float, min_lat: float, max_lat: float, orthometric=False):
        """Create a regional subset, supporting SIGNIFICANTLY faster queries.

        Parameters
        ----------
        min_lon : float
            Minimum longitude extent of the region, see init `degrees`.
        max_lon : float
            Maximum longitude extent of the region, see init `degrees`.
        min_lat : float
            Minimum latitude extent of the region, see init `degrees`.
        max_lat : float
            Maximum latitude extent of the region, see init `degrees`.
        orthometric : bool, optional
            Exclude the geoid heights from the result.

        Returns
        -------
        ElevationRegion
            Elevation subset that only supports queries within its region, but
            SIGNIFICANTLY faster within the region!

        Raises
        ------
        ValueError
            If the longitude bounds span 360 degrees or more, no DEM file
            intersects the region, or the merged tiles do not form an evenly
            spaced grid.

        Notes
        -----
        Longitude bounds outside [-180, 180] (e.g., from padding) are wrapped
        into range, so `min_lon` > `max_lon` describes a region crossing the
        dateline.

        """
        min_lon, max_lon = _wrap_bounds(min_lon, max_lon, 180 if self.degrees else np.pi)
        files = self._regional_files(min_lon, max_lon, min_lat, max_lat, allow_empty=False)
        files = sorted(files)

        if not self.degrees:
            min_lon, max_lon, min_lat, max_lat = np.rad2deg((min_lon, max_lon, min_lat, max_lat))

        # Load the height arrays for each file.
        fill_val = None
        tiles = []
        resolutions = []
        for filepath in files:
            rds = self.load_file(filepath)
            tile_hts = self._slice_file(
                rds,
                min_lon,
                max_lon,
                min_lat,
                max_lat,
                orthometric=orthometric,
                fill_val=fill_val,
            )
            resolutions.append(rds.resolution)
            fill_val = rds.attrs["_FillValue"]

            # Special case of wrapping the dateline.
            if min_lon > max_lon and tile_hts["x"].max().item() < min_lon:
                tile_hts["x"] = tile_hts["x"] + 360

            tiles.append(tile_hts)

        # Handle rare case of mismatched resolutions (near poles).
        if not all(resolutions[0][0] == x and resolutions[0][1] == y for x, y in resolutions):
            xmin_res = min(x for x, y in resolutions)  # Positive.
            ymin_res = max(y for x, y in resolutions)  # Negative.

            bounds = []
            xmin, xmax = None, None
            ymin, ymax = None, None
            for ith, (xres, yres) in enumerate(resolutions):
                tile = tiles[ith]
                bounds.append(
                    (
                        tile["x"].min().item() - xres / 2,
                        tile["x"].max().item() + xres / 2,
                        tile["y"].min().item() + yres / 2,
                        tile["y"].max().item() - yres / 2,
                    )
                )
                if ith == 0:
                    xmin, xmax, ymin, ymax = bounds[-1]
                else:
                    xmin = min(xmin, bounds[-1][0])
                    xmax = max(xmax, bounds[-1][1])
                    ymin = min(ymin, bounds[-1][2])
                    ymax = max(ymax, bounds[-1][3])

            xcoord = np.arange(xmin + xmin_res / 2, xmax, xmin_res)  # Increasing.
            ycoord = np.arange(ymax + ymin_res / 2, ymin, ymin_res)  # Decreasing.

            new_tiles = []
            for ith, ((xmin, xmax, ymin, ymax), tile) in enumerate(zip(bounds, tiles)):
                ix = (xcoord > xmin) & (xcoord < xmax)
                iy = (ycoord > ymin) & (ycoord < ymax)
                new_tiles.append(
                    tile.interp(
                        dict(x=xcoord[ix], y=ycoord[iy]), method="nearest", kwargs=dict(fill_value="extrapolate")
                    )
                )
            tiles = new_tiles

        hts = xr.combine_by_coords(tiles, combine_attrs="drop_conflicts", join="outer")

        # `ElevationRegion` indexes by a constant step, so a gap or overlap between tiles would misplace heights.
        for dim in ("x", "y"):
            steps = np.diff(hts[dim].values)
            if steps.size and not np.allclose(steps, steps[0], rtol=0, atol=1e-3 * abs(steps[0])):
                raise ValueError(
                    f"Merged DEM tiles are not evenly spaced in [{dim}] for lon=[{min_lon}, {max_lon}],"
                    f" lat=[{min_lat}, {max_lat}] (degrees); steps range [{steps.min()}, {steps.max()}]"
                )

        if not self.degrees:
            hts["x"] = np.deg2rad(hts["x"])
            hts["y"] = np.deg2rad(hts["y"])

        return ElevationRegion.from_xarray(
            hts,
            orthometric=orthometric,
            degrees=self.degrees,
            meters=self.meters,
        )


class ElevationRegion:
    """High-level class for accessing elevation data from an optimized
    pre-cached dataset.
    """

    def __init__(
        self,
        data: np.ndarray,
        ulx: float,
        uly: float,
        dx: float,
        dy: float,
        orthometric=None,
        meters: bool | None = None,
        degrees: bool | None = None,
    ):
        """Initialize the region's elevation data.

        Parameters
        ----------
        data : np.ndarray
        ulx : float
            Upper left longitude point.
        uly : float
            Upper left latitude point.
        dx : float
            Longitude pixel width.
        dy : float
            Latitude pixel width.
        orthometric : bool, optional
            Exclude the geoid heights from the result.
        meters : bool, optional
            Height in kilometers or meters.
        degrees : bool, optional
            Expect lon/lat queries in degrees or radians.

        """
        self.data = data
        self.ulx = ulx
        self.uly = uly
        self.dx = dx
        self.dy = dy

        self.orthometric = orthometric
        self.meters = meters
        self.degrees = degrees

        self.lrx = ulx + dx * data.shape[1]
        self.lry = uly + dy * data.shape[0]
        self._wrap = 360 if degrees else np.deg2rad(360)

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(ul=[{self.ulx:.6f}, {self.uly:.6f}], lr=[{self.lrx:.6f}, {self.lry:.6f}]"
            f", res=[{self.dx:.6f}, {self.dy:.6f}], shape=[{self.data.shape}])"
        )

    @classmethod
    def from_xarray(cls, hts: xr.DataArray, **kwargs):
        """Create a region from an xarray data array.

        Parameters
        ----------
        hts : xr.DataArray
            Elevation data with lon/lat coordinates (x/y).
        kwargs : dict
            See init arguments.

        Returns
        -------
        ElevationRegion
            Elevation region from an xarray data array.

        """
        if "x" not in hts.dims or "y" not in hts.dims:
            raise ValueError(f'Unable to create a region without "x" and "y" dimensions: {hts.dims}')
        if hts.sizes["x"] == 0 or hts.sizes["y"] == 0:
            raise ValueError(f"Unable to create a region with zero-sized dimension: {hts.sizes}")

        dx = hts["x"].values[1] - hts["x"].values[0]
        dy = hts["y"].values[1] - hts["y"].values[0]

        ulx = hts["x"].values[0]
        uly = hts["y"].values[0]

        data = hts.values

        return cls(data, ulx, uly, dx, dy, **kwargs)

    @track_performance
    def query(self, lon: np.ndarray | float, lat: np.ndarray | float, orthometric=None) -> np.ndarray | float:
        """Query the surface (DEM + geoid) height above the ellipsoid a given
        lon/lat.

        Parameters
        ----------
        lon : np.ndarray or float
            Longitude in degrees or radians, see init `degrees`.
        lat : np.ndarray or float
            Latitude in degrees or radians, see init `degrees`.
        orthometric : bool, optional
            Included for backwards compatibility with the slower Elevation
            implementation. Ignored if not specified, otherwise it must match
            the value used to create this region.

        Returns
        -------
        np.ndarray or float
            Surface (DEM and geoid (unless orthometric=True)) height above the
            ellipsoid. Default is kilometers unless init variable `meters` was
            True.

        Raises
        ------
        ValueError
            If any point is outside the region (see `contains`). The message
            gives the number of such points and the first one's index and
            lon/lat as given.

        """
        if orthometric is not None and self.orthometric is not None and orthometric != self.orthometric:
            raise ValueError(f"Region was created with orthometric={self.orthometric}, unable to change!")

        in_scalar = np.isscalar(lon)
        if in_scalar != np.isscalar(lat) or (not in_scalar and (len(lon) != len(lat) or len(lon) == 0)):
            raise ValueError("Inputs must be of same length and not empty!")

        ix, iy, is_inside = self._locate(lon, lat)
        if not is_inside.all():
            idx_out = np.flatnonzero(~is_inside)
            first = idx_out[0]
            raise ValueError(
                f"[{idx_out.size}/{is_inside.size}] points are outside the elevation region, first at index [{first}]"
                f" lon=[{np.ravel(lon)[first]}], lat=[{np.ravel(lat)[first]}]; region lon=[{self.ulx}, {self.lrx}),"
                f" lat=({self.lry}, {self.uly}]"
            )

        val = self.data[iy, ix]
        return val[0] if in_scalar else val

    def contains(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """Test which points `query` can look up.

        Parameters
        ----------
        lon : np.ndarray
            Longitude in degrees or radians, see init `degrees`.
        lat : np.ndarray
            Latitude in degrees or radians, see init `degrees`.

        Returns
        -------
        np.ndarray
            True where the point is inside the region. The region runs from
            the first pixel's center to the last pixel's far edge, in both
            longitude and latitude. NaN coordinates are outside.

        """
        return self._locate(lon, lat)[2]

    def _locate(self, lon, lat) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pixel indices of each point (1-D) and whether it is inside the region."""
        lon = np.atleast_1d(np.asarray(lon, dtype=float))
        lat = np.atleast_1d(np.asarray(lat, dtype=float))

        # A region that crosses the dateline is stored with longitudes past +180.
        if self.lrx > self._wrap / 2:
            lon = np.where(lon < self.ulx, lon + self._wrap, lon)

        is_inside = (self.ulx <= lon) & (lon < self.lrx) & (self.uly >= lat) & (lat > self.lry)
        ix = np.zeros(lon.shape, dtype=np.int64)
        iy = np.zeros(lat.shape, dtype=np.int64)
        ix[is_inside] = (lon[is_inside] - self.ulx + self.dx / 2) / self.dx
        iy[is_inside] = (lat[is_inside] - self.uly + self.dy / 2) / self.dy
        is_inside &= (ix < self.data.shape[1]) & (iy < self.data.shape[0])
        return ix, iy, is_inside

    @track_performance
    def local_minmax(self, lon=None, lat=None, pad=None) -> tuple[float, float]:
        """Compute local min/max elevation. Simply assumes the region is the
        same as the locality, returning its min/max.

        Parameters
        ----------
        lon, lat, pad
            Ignored.

        Returns
        -------
        float, float
            Min and max elevation for the region.

        """
        # TODO: Support sub-setting the region? Can't expand, so why bother?!
        # TODO: Throws `RuntimeWarning` if all NaNs, check in init?
        vmin = np.nanmin(self.data)
        vmax = np.nanmax(self.data)
        return vmin, vmax
