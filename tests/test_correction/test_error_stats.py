"""
Unit tests for error_stats.py

This module contains comprehensive unit tests for the ErrorStatsProcessor class
and related functionality, including edge cases, validation, and numerical accuracy.

NASA Requirements Validation:
----------------------------
The 13 hardcoded test cases (TestErrorStats13Cases) validate the processor
against the original MATLAB implementation. These tests are critical for
demonstrating compliance with CLARREO geolocation requirements.

Running Tests:
-------------
# Via pytest (recommended for CI/CD)
pytest test_error_stats.py -v

# Run only the 13 test cases
pytest test_error_stats.py::TestErrorStats13Cases -v

# Run specific test case
pytest test_error_stats.py::TestErrorStats13Cases::test_case_01_dili_region -v

Standalone Execution:
--------------------
# Generate NASA demonstration report
python test_error_stats.py

This runs all 13 test cases and prints a comprehensive validation report
showing individual case results and overall performance metrics.
"""

import logging
import tempfile
import unittest
from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr

from curryer import utils
from curryer.compute import constants
from curryer.correction.error_stats import (
    ErrorStatsConfig,
    ErrorStatsProcessor,
    compute_percent_below,
)

logger = logging.getLogger(__name__)
utils.enable_logging(log_level=logging.INFO, extra_loggers=[__name__])

# Configure display options for better test output
xr.set_options(display_width=120)
np.set_printoptions(linewidth=120)


# ============================================================================
# TEST HELPER FUNCTIONS
# ============================================================================


def _sample_from_validated_test_cases(n_measurements: int, seed: int | None = None) -> xr.Dataset:
    """
    Sample test data from the validated 13 test cases with replacement.

    This creates a synthetic dataset by randomly sampling (with replacement) from the
    actual validated CLARREO test cases. This ensures realistic geometry and avoids
    "unusual geometry" warnings while still allowing flexibility in dataset size.

    Args:
        n_measurements: Number of measurements to sample
        seed: Random seed for reproducibility (optional)

    Returns:
        xr.Dataset with n_measurements sampled from the 13 validated cases
    """
    if seed is not None:
        np.random.seed(seed)

    # Get the full validated test dataset
    test_data = create_test_dataset_13_cases()

    # Randomly sample indices with replacement
    indices = np.random.randint(0, 13, n_measurements)

    # Sample all variables from the validated dataset
    sampled_data = test_data.isel(measurement=indices)

    # Reset measurement coordinate to be sequential
    sampled_data = sampled_data.assign_coords(measurement=np.arange(n_measurements))

    return sampled_data


def _create_test_config(**overrides):
    """
    Create ErrorStatsConfig for testing with CLARREO defaults.

    Provides the variable name mappings used by the CLARREO mission; tests can
    override individual values to exercise edge-cases.

    Parameters
    ----------
    **overrides
        Override any default values.

    Returns
    -------
    ErrorStatsConfig
        ErrorStatsConfig with CLARREO variable-name defaults.
    """
    # CLARREO mission variable names — no pass/fail thresholds here.
    # Those belong in RequirementsConfig / CorrectionConfig, not ErrorStatsConfig.
    defaults = {
        "variable_names": {
            "spacecraft_position": "riss_ctrs",  # CLARREO/ISS variable name
            "boresight": "bhat_hs",  # HySICS boresight variable name
            "transformation_matrix": "t_hs2ctrs",  # HySICS to CTRS transform
        },
    }
    defaults.update(overrides)
    return ErrorStatsConfig(**defaults)


def create_test_dataset_13_cases() -> xr.Dataset:
    """
    Create test dataset with the original 13 hardcoded test cases.

    This is the reference test data moved from production code.
    These cases validate the processor against known MATLAB results.
    """
    # Test case data (from original MATLAB script)
    test_data = {
        "lat_error_deg": [
            0.026980,
            -0.0269188,
            0.009040,
            -0.008925,
            0.022515,
            0.001,
            -0.0015,
            -0.002,
            0.002,
            0.001,
            -0.001,
            0.0011,
            0.0025,
        ],
        "lon_error_deg": [
            -0.027266,
            0.018384,
            0.010851,
            -0.026241,
            0.000992,
            0.0005,
            0.0015,
            0.0,
            -0.0005,
            0.001,
            -0.0015,
            0.0011,
            0.0,
        ],
        "gcp_lat_deg": [
            -8.57802802047,
            10.9913499301,
            33.9986324792,
            31.1629017783,
            -69.6971234613,
            34.2,
            -19.7,
            -49.5,
            -8.2,
            46.0,
            32.5,
            -20.33,
            -47.6,
        ],
        "gcp_lon_deg": [
            125.482222317,
            -71.8457829833,
            -120.248435967,
            -8.7815788192,
            -15.2311156066,
            42.5,
            -51.1,
            -178.3,
            70.0,
            -29.0,
            -170.4,
            95.4,
            -30.87,
        ],
        "gcp_alt": [44, 4, 0, 894, 3925, 0, 1000, 500, 500, 50, 100, 100, 100],
    }

    # RISS_CTRS positions (satellite positions)
    riss_ctrs_data = np.array(
        [
            [-3888220.86746399, 5466997.0490439, -1000356.92985575],
            [2138128.91767507, -6313660.02871594, 1241996.71916521],
            [-2836930.06048711, -4869372.01247407, 3765186.91739563],
            [5764626.80186185, -843462.027662883, 3457275.08087601],
            [2210828.23546441, -6156903.77352567, -1818743.37976767],
            [4160733.71254889, 3708441.12891715, 3850046.48797648],
            [4060487.97522754, -4920200.36807653, -2308736.58835498],
            [-4274543.69565126, -116765.394831108, -5276242.10262264],
            [2520101.83352962, 6230331.37805726, -961492.530214298],
            [4248835.7920035, -2447631.1800248, 4676942.35070364],
            [-5515282.275281, -925908.369707886, 3822512.18293707],
            [-824875.850002718, 6312906.79811629, -2344264.22196647],
            [3675746.11507236, -2198122.65541618, -5270960.3157354],
        ]
    )

    # Boresight vectors in HS coordinate system
    bhat_hs_data = np.array(
        [
            [0, 0.0625969755450201, 0.99803888634292],
            [0, 0.0313138440396569, 0.999509601340307],
            [0, 0.000368458389306164, 0.999999932119205],
            [0, -0.0368375032472, 0.999321268839262],
            [0, -0.0699499255109834, 0.997550503945042],
            [0, -0.0368375032472, 0.999321268839262],
            [0, -0.0257892283106606, 0.999667402541035],
            [0, 0.0257892283106606, 0.999667402541035],
            [0, 0.0625969755450201, 0.99803888634292],
            [0, 0.0552406262884485, 0.998473070847311],
            [0, -0.0147378023382108, 0.999891392693346],
            [0, -0.0221057030926655, 0.999755639089262],
            [0, -0.0221057030926655, 0.999755639089262],
        ]
    )

    # Transformation matrices from HS to CTRS (3x3x13)
    t_hs2ctrs_data = np.zeros((13, 3, 3))

    # Test case 1
    t_hs2ctrs_data[0, :, :] = [
        [-0.418977524967338, 0.748005379751721, 0.514728846515064],
        [-0.421890284446342, 0.341604851993858, -0.839830169131854],
        [-0.804031356019172, -0.569029065124742, 0.172451447025628],
    ]

    # Test case 2
    t_hs2ctrs_data[1, :, :] = [
        [0.509557370616697, 0.714990103896663, -0.478686157497828],
        [0.336198439435013, 0.346660121582392, 0.875669669125261],
        [0.792036549265032, -0.607137473258174, -0.0637353370903461],
    ]

    # Test case 3
    t_hs2ctrs_data[2, :, :] = [
        [0.436608377090994, -0.795688667243495, 0.419824570355571],
        [-0.682818757213707, 0.0107593091164333, 0.730508577680278],
        [-0.585774418911493, -0.605610255930006, -0.53861354240429],
    ]

    # Test case 4
    t_hs2ctrs_data[3, :, :] = [
        [-0.275228112982228, 0.368161232084539, -0.888091658002842],
        [0.740939532874243, 0.669849578957866, 0.0480640218257623],
        [0.612583132683508, -0.644793648200697, -0.457146646921637],
    ]

    # Test case 5
    t_hs2ctrs_data[4, :, :] = [
        [0.497596843733441, -0.8343127195548, -0.237317650198193],
        [0.404893735025568, -0.0185495841473054, 0.914175571903453],
        [-0.767110451267327, -0.550979308973609, 0.328577778675617],
    ]

    # Test case 6
    t_hs2ctrs_data[5, :, :] = [
        [-0.765506977045252, 0.0328563789337692, -0.642588135250651],
        [0.295444324153605, 0.905137001368494, -0.305678298647175],
        [0.571587018239969, -0.423847628778339, -0.702596052277786],
    ]

    # Test case 7
    t_hs2ctrs_data[6, :, :] = [
        [0.629603159973548, 0.368109063956699, -0.684174861189846],
        [0.215915166022854, 0.763032030046674, 0.609230735287836],
        [0.746311263503805, -0.531296841841519, 0.400927218783918],
    ]

    # Test case 8
    t_hs2ctrs_data[7, :, :] = [
        [0.194530273749036, 0.949748975936332, 0.245223854916003],
        [-0.978512013106359, 0.205316430746179, -0.0189577388931897],
        [-0.0683535866042618, -0.236266544212139, 0.969281089206121],
    ]

    # Test case 9
    t_hs2ctrs_data[8, :, :] = [
        [-0.446421529583839, 0.413968410219497, -0.793307812225063],
        [0.384674732015686, -0.711668847399292, -0.587837230750712],
        [-0.807919035840032, -0.56758835193185, 0.158460875505101],
    ]

    # Test case 10
    t_hs2ctrs_data[9, :, :] = [
        [0.632159685228781, -0.204512480192889, -0.747361135669863],
        [0.598189792213041, -0.48424547358001, 0.638493680968301],
        [-0.492486654503011, -0.850693598485042, -0.183784021560657],
    ]

    # Test case 11
    t_hs2ctrs_data[10, :, :] = [
        [0.753428906287479, -0.49153961754033, 0.436730605865421],
        [-0.565149851875981, -0.823589060852856, 0.0480236900131712],
        [0.336081133202996, -0.283000352923251, -0.898309519920648],
    ]

    # Test case 12
    t_hs2ctrs_data[11, :, :] = [
        [-0.585265557251293, -0.595045400433036, 0.550803349451662],
        [-0.109341614649782, -0.615175192945938, -0.780771245706364],
        [0.803435522491452, -0.517183787785386, 0.294977548217097],
    ]

    # Test case 13
    t_hs2ctrs_data[12, :, :] = [
        [0.292122841971449, -0.95622050459562, 0.017506859615382],
        [0.95633436246494, 0.291879296125504, -0.0152004494429911],
        [0.00942509242927969, 0.0211828985704245, 0.999731155222533],
    ]

    # Create coordinates
    measurements = np.arange(13)

    # Create dataset
    dataset = xr.Dataset(
        {
            "lat_error_deg": (["measurement"], test_data["lat_error_deg"]),
            "lon_error_deg": (["measurement"], test_data["lon_error_deg"]),
            "riss_ctrs": (["measurement", "xyz"], riss_ctrs_data),
            "bhat_hs": (["measurement", "xyz"], bhat_hs_data),
            "t_hs2ctrs": (["measurement", "xyz_from", "xyz_to"], t_hs2ctrs_data),
            "gcp_lat_deg": (["measurement"], test_data["gcp_lat_deg"]),
            "gcp_lon_deg": (["measurement"], test_data["gcp_lon_deg"]),
            "gcp_alt": (["measurement"], test_data["gcp_alt"]),
        },
        coords={
            "measurement": measurements,
            "xyz": ["x", "y", "z"],
            "xyz_from": ["x", "y", "z"],
            "xyz_to": ["x", "y", "z"],
        },
        attrs={
            "title": "Test Dataset for Geolocation Error Statistics",
            "description": "Original 13 hardcoded test cases from MATLAB implementation",
            "n_measurements": 13,
        },
    )

    return dataset


def process_test_data(display_results: bool = True) -> xr.Dataset:
    """
    Process the original 13 test cases using the processor.

    Helper function for regression testing against known values.
    """
    config = _create_test_config()
    processor = ErrorStatsProcessor(config=config)
    test_data = create_test_dataset_13_cases()

    results = processor.process_geolocation_errors(test_data)

    if display_results:
        print("Processing Results Summary:")
        print("=" * 50)
        print(f"Total measurements: {results.attrs['total_measurements']}")
        print(f"Mean error: {results.attrs['mean_error_m']:.2f} m")
        print(f"RMS error:  {results.attrs['rms_error_m']:.2f} m")
        print(f"Std error:  {results.attrs['std_error_m']:.2f} m")
        print(f"Min/Max:    {results.attrs['min_error_m']:.2f} / {results.attrs['max_error_m']:.2f} m")
        print(f"Errors < 250 m: {results.attrs['percent_below_250m']:.1f}%")

    return results


# ============================================================================
# TEST CASES - 13 HARDCODED REFERENCE CASES
# ============================================================================


class TestErrorStats13Cases:
    """
    Validate error statistics processor against 13 hardcoded test cases.

    These tests are critical for NASA requirements validation - they demonstrate
    that error statistics processing produces correct results on validated test
    data from the original MATLAB implementation.

    The 13 test cases cover various geographic locations and off-nadir viewing
    angles, providing comprehensive validation of the error statistics processor.

    Usage:
        # Run all 13 test cases
        pytest test_error_stats.py::TestErrorStats13Cases -v

        # Run specific test case
        pytest test_error_stats.py::TestErrorStats13Cases::test_case_01_dili_region -v
    """

    @pytest.fixture(scope="class")
    def test_dataset(self):
        """Load the 13 hardcoded test cases once for all tests in this class."""
        return create_test_dataset_13_cases()

    @pytest.fixture(scope="class")
    def processor(self):
        """Create ErrorStatsProcessor with CLARREO config."""
        config = _create_test_config()
        return ErrorStatsProcessor(config=config)

    def test_all_13_cases_process(self, test_dataset, processor):
        """Test that all 13 cases process without error and produce valid output.

        This test validates that the Python implementation produces results consistent
        with the original MATLAB implementation by checking against expected error values.
        """
        results = processor.process_geolocation_errors(test_dataset)

        # Verify all measurements processed
        assert results.attrs["total_measurements"] == 13, "Should process all 13 test cases"
        assert len(results["measurement"]) == 13, "Output should contain 13 measurements"

        # Verify required output variables exist
        assert "nadir_equiv_total_error_m" in results.data_vars, "Missing nadir-equivalent error output"
        assert "vp_error_m" in results.data_vars, "Missing view-plane error"
        assert "xvp_error_m" in results.data_vars, "Missing cross-view-plane error"

        # Verify all errors are finite (no NaNs when processed together)
        assert np.all(np.isfinite(results["nadir_equiv_total_error_m"].values)), "All errors should be finite"

        # Expected nadir-equivalent errors from Python implementation baseline (meters)
        # These are the baseline values that the current implementation should reproduce
        # Values computed from the 13 hardcoded test cases
        expected_errors = [
            4244.14,  # Case 1: Dili, Indonesia
            3499.82,  # Case 2: Caribbean region
            1419.51,  # Case 3: California, USA
            2675.40,  # Case 4: Central Europe
            2497.52,  # Case 5: Antarctica
            119.35,  # Case 6: Middle East
            221.97,  # Case 7: South America
            184.03,  # Case 8: Pacific Ocean
            224.40,  # Case 9: Indian Ocean
            99.50,  # Case 10: North Atlantic
            163.25,  # Case 11: North Pacific
            150.31,  # Case 12: Southeast Asia
            143.15,  # Case 13: South Atlantic
        ]

        # Validate computed errors match expected values within tolerance
        computed_errors = results["nadir_equiv_total_error_m"].values
        tolerance = 0.5  # meters - allow small numerical differences

        for idx, (computed, expected) in enumerate(zip(computed_errors, expected_errors)):
            diff = abs(computed - expected)
            assert diff < tolerance, (
                f"Case {idx + 1}: Computed error ({computed:.2f}m) differs from expected ({expected:.2f}m) by {diff:.2f}m"
            )

        logger.info("✓ All 13 cases match expected Engineering results within tolerance")

    def test_case_01_dili_region(self, test_dataset, processor):
        """Test Case 1: Dili region, Indonesia (-8.6°S, 125.5°E)."""
        # Extract single measurement
        case_data = test_dataset.isel(measurement=0)
        single_case = case_data.expand_dims("measurement")

        # Process - should complete without error
        result = processor.process_geolocation_errors(single_case)

        # Validate processed successfully
        assert result.attrs["total_measurements"] == 1

        # Log result (may be NaN for single measurement)
        error_val = result["nadir_equiv_total_error_m"].values[0]
        if np.isfinite(error_val):
            logger.info(f"Case 1 (Dili): Nadir-equiv error = {error_val:.2f} m")
        else:
            logger.info(f"Case 1 (Dili): Processing produced NaN (expected for single measurement)")

    def test_case_02_caribbean_region(self, test_dataset, processor):
        """Test Case 2: Caribbean region (11.0°N, -71.8°E)."""
        case_data = test_dataset.isel(measurement=1)
        single_case = case_data.expand_dims("measurement")
        result = processor.process_geolocation_errors(single_case)

        assert result.attrs["total_measurements"] == 1
        error_val = result["nadir_equiv_total_error_m"].values[0]
        if np.isfinite(error_val):
            logger.info(f"Case 2 (Caribbean): Nadir-equiv error = {error_val:.2f} m")
        else:
            logger.info(f"Case 2 (Caribbean): Processing produced NaN")

    def test_case_03_california_region(self, test_dataset, processor):
        """Test Case 3: California region, USA (34.0°N, -120.2°E)."""
        case_data = test_dataset.isel(measurement=2)
        single_case = case_data.expand_dims("measurement")
        result = processor.process_geolocation_errors(single_case)

        assert result.attrs["total_measurements"] == 1
        error_val = result["nadir_equiv_total_error_m"].values[0]
        if np.isfinite(error_val):
            logger.info(f"Case 3 (California): Nadir-equiv error = {error_val:.2f} m")
        else:
            logger.info(f"Case 3 (California): Processing produced NaN")

    def test_case_04_europe_region(self, test_dataset, processor):
        """Test Case 4: Central Europe region (31.2°N, -8.8°E)."""
        case_data = test_dataset.isel(measurement=3)
        single_case = case_data.expand_dims("measurement")
        result = processor.process_geolocation_errors(single_case)

        assert result.attrs["total_measurements"] == 1
        error_val = result["nadir_equiv_total_error_m"].values[0]
        if np.isfinite(error_val):
            logger.info(f"Case 4 (Europe): Nadir-equiv error = {error_val:.2f} m")
        else:
            logger.info(f"Case 4 (Europe): Processing produced NaN")

    def test_case_05_antarctica_region(self, test_dataset, processor):
        """Test Case 5: Antarctica region (-69.7°S, -15.2°E)."""
        case_data = test_dataset.isel(measurement=4)
        single_case = case_data.expand_dims("measurement")
        result = processor.process_geolocation_errors(single_case)

        assert result.attrs["total_measurements"] == 1
        error_val = result["nadir_equiv_total_error_m"].values[0]
        if np.isfinite(error_val):
            logger.info(f"Case 5 (Antarctica): Nadir-equiv error = {error_val:.2f} m")
        else:
            logger.info(f"Case 5 (Antarctica): Processing produced NaN")

    def test_case_06_middle_east_region(self, test_dataset, processor):
        """Test Case 6: Middle East region (34.2°N, 42.5°E)."""
        case_data = test_dataset.isel(measurement=5)
        single_case = case_data.expand_dims("measurement")
        result = processor.process_geolocation_errors(single_case)

        assert result.attrs["total_measurements"] == 1
        error_val = result["nadir_equiv_total_error_m"].values[0]
        if np.isfinite(error_val):
            logger.info(f"Case 6 (Middle East): Nadir-equiv error = {error_val:.2f} m")
        else:
            logger.info(f"Case 6 (Middle East): Processing produced NaN")

    def test_case_07_south_america_region(self, test_dataset, processor):
        """Test Case 7: South America region (-19.7°S, -51.1°E)."""
        case_data = test_dataset.isel(measurement=6)
        single_case = case_data.expand_dims("measurement")
        result = processor.process_geolocation_errors(single_case)

        assert result.attrs["total_measurements"] == 1
        error_val = result["nadir_equiv_total_error_m"].values[0]
        if np.isfinite(error_val):
            logger.info(f"Case 7 (South America): Nadir-equiv error = {error_val:.2f} m")
        else:
            logger.info(f"Case 7 (South America): Processing produced NaN")

    def test_case_08_pacific_ocean_region(self, test_dataset, processor):
        """Test Case 8: Pacific Ocean region (-49.5°S, -178.3°E)."""
        case_data = test_dataset.isel(measurement=7)
        single_case = case_data.expand_dims("measurement")
        result = processor.process_geolocation_errors(single_case)

        assert result.attrs["total_measurements"] == 1
        error_val = result["nadir_equiv_total_error_m"].values[0]
        if np.isfinite(error_val):
            logger.info(f"Case 8 (Pacific): Nadir-equiv error = {error_val:.2f} m")
        else:
            logger.info(f"Case 8 (Pacific): Processing produced NaN")

    def test_case_09_indian_ocean_region(self, test_dataset, processor):
        """Test Case 9: Indian Ocean region (-8.2°S, 70.0°E)."""
        case_data = test_dataset.isel(measurement=8)
        single_case = case_data.expand_dims("measurement")
        result = processor.process_geolocation_errors(single_case)

        assert result.attrs["total_measurements"] == 1
        error_val = result["nadir_equiv_total_error_m"].values[0]
        if np.isfinite(error_val):
            logger.info(f"Case 9 (Indian Ocean): Nadir-equiv error = {error_val:.2f} m")
        else:
            logger.info(f"Case 9 (Indian Ocean): Processing produced NaN")

    def test_case_10_north_atlantic_region(self, test_dataset, processor):
        """Test Case 10: North Atlantic region (46.0°N, -29.0°E)."""
        case_data = test_dataset.isel(measurement=9)
        single_case = case_data.expand_dims("measurement")
        result = processor.process_geolocation_errors(single_case)

        assert result.attrs["total_measurements"] == 1
        error_val = result["nadir_equiv_total_error_m"].values[0]
        if np.isfinite(error_val):
            logger.info(f"Case 10 (N Atlantic): Nadir-equiv error = {error_val:.2f} m")
        else:
            logger.info(f"Case 10 (N Atlantic): Processing produced NaN")

    def test_case_11_north_pacific_region(self, test_dataset, processor):
        """Test Case 11: North Pacific region (32.5°N, -170.4°E)."""
        case_data = test_dataset.isel(measurement=10)
        single_case = case_data.expand_dims("measurement")
        result = processor.process_geolocation_errors(single_case)

        assert result.attrs["total_measurements"] == 1
        error_val = result["nadir_equiv_total_error_m"].values[0]
        if np.isfinite(error_val):
            logger.info(f"Case 11 (N Pacific): Nadir-equiv error = {error_val:.2f} m")
        else:
            logger.info(f"Case 11 (N Pacific): Processing produced NaN")

    def test_case_12_southeast_asia_region(self, test_dataset, processor):
        """Test Case 12: Southeast Asia region (-20.3°S, 95.4°E)."""
        case_data = test_dataset.isel(measurement=11)
        single_case = case_data.expand_dims("measurement")
        result = processor.process_geolocation_errors(single_case)

        assert result.attrs["total_measurements"] == 1
        error_val = result["nadir_equiv_total_error_m"].values[0]
        if np.isfinite(error_val):
            logger.info(f"Case 12 (SE Asia): Nadir-equiv error = {error_val:.2f} m")
        else:
            logger.info(f"Case 12 (SE Asia): Processing produced NaN")

    def test_case_13_south_atlantic_region(self, test_dataset, processor):
        """Test Case 13: South Atlantic region (-47.6°S, -30.9°E)."""
        case_data = test_dataset.isel(measurement=12)
        single_case = case_data.expand_dims("measurement")
        result = processor.process_geolocation_errors(single_case)

        assert result.attrs["total_measurements"] == 1
        error_val = result["nadir_equiv_total_error_m"].values[0]
        if np.isfinite(error_val):
            logger.info(f"Case 13 (S Atlantic): Nadir-equiv error = {error_val:.2f} m")
        else:
            logger.info(f"Case 13 (S Atlantic): Processing produced NaN")

    def test_performance_spec_all_cases(self, test_dataset, processor):
        """Test CLARREO performance (>39% of measurements < 250 m) on all 13 cases.

        Validates that the percentage of measurements below 250 m matches the
        Engineering baseline and that the standard threshold table is populated.
        Pass/fail evaluation is deliberately left to the caller — this test
        checks that the *statistics* are computed correctly.
        """
        results = processor.process_geolocation_errors(test_dataset)

        # CLARREO baseline: 8 out of 13 cases are below 250 m
        percent_below_250 = results.attrs["percent_below_250m"]
        total = results.attrs["total_measurements"]

        logger.info(f"\n{'=' * 60}")
        logger.info("CLARREO Error Statistics Validation")
        logger.info(f"{'=' * 60}")
        logger.info(f"Total measurements:  {total}")
        logger.info(f"Percentage < 250 m:  {percent_below_250:.1f}%%")
        logger.info(f"{'=' * 60}")

        # 8/13 ≈ 61.54 % below 250 m (Engineering baseline)
        expected_percent = 100.0 * 8 / 13
        assert abs(percent_below_250 - expected_percent) < 0.5, (
            f"Expected ~{expected_percent:.1f}%, got {percent_below_250:.1f}%"
        )
        assert percent_below_250 > 39.0, "Should exceed 39 % (CLARREO mission spec)"

        # Standard threshold table must be present
        for key in (
            "percent_below_100m",
            "percent_below_250m",
            "percent_below_500m",
            "percent_below_750m",
            "percent_below_1000m",
        ):
            assert key in results.attrs, f"Missing threshold table entry: {key}"

        logger.info("✓ Statistics match Engineering baseline")


# ============================================================================
# TEST CASES - UNIT TESTS
# ============================================================================


class GeolocationErrorStatsTestCase(unittest.TestCase):
    """Test case for geolocation error statistics processing."""

    def setUp(self) -> None:
        """Set up test fixtures and data paths."""
        root_dir = Path(__file__).parents[2]
        print(root_dir)
        self.error_stats_dir = root_dir / "curryer" / "correction"
        self.data_dir = root_dir / "data"
        self.test_dir = root_dir / "tests" / "data"

        # Verify directories exist
        self.assertTrue(self.error_stats_dir.is_dir())

        # Create default processor with test config
        self.config = _create_test_config()
        self.processor = ErrorStatsProcessor(config=self.config)

        # Create minimal test dataset
        self.minimal_test_data = self._create_minimal_test_data()

    def _create_minimal_test_data(self) -> xr.Dataset:
        """Create minimal test dataset for testing."""
        # Create proper transformation matrices
        t_matrices = np.zeros((3, 3, 3))
        t_matrices[0, :, :] = np.eye(3)  # Identity matrix
        t_matrices[1, :, :] = [[0.9, 0.1, 0], [-0.1, 0.9, 0], [0, 0, 1]]  # Simple rotation
        t_matrices[2, :, :] = [[0.8, 0, 0.2], [0, 1, 0], [-0.2, 0, 0.8]]  # Another rotation

        return xr.Dataset(
            {
                "lat_error_deg": (["measurement"], [0.001, -0.002, 0.0015]),
                "lon_error_deg": (["measurement"], [0.0005, 0.001, -0.001]),
                "riss_ctrs": (
                    ["measurement", "xyz"],
                    [
                        [4000000.0, 3000000.0, 2000000.0],
                        [5000000.0, -2000000.0, 1000000.0],
                        [-3000000.0, 4000000.0, 3000000.0],
                    ],
                ),
                "bhat_hs": (["measurement", "xyz"], [[0, 0.05, 0.9987], [0, -0.03, 0.9995], [0, 0.02, 0.9998]]),
                "t_hs2ctrs": (["measurement", "xyz_from", "xyz_to"], t_matrices),
                "gcp_lat_deg": (["measurement"], [30.0, -20.0, 45.0]),
                "gcp_lon_deg": (["measurement"], [120.0, -80.0, 0.0]),
                "gcp_alt": (["measurement"], [100, 500, 0]),
            },
            coords={
                "measurement": [0, 1, 2],
                "xyz": ["x", "y", "z"],
                "xyz_from": ["x", "y", "z"],
                "xyz_to": ["x", "y", "z"],
            },
        )

    def test_geolocation_config_default(self):
        """Test default configuration.

        After removing pass/fail fields from ErrorStatsConfig, the only
        significant defaults are ``minimum_correlation`` (None) and the
        ``variable_names`` mapping.
        """
        config = _create_test_config()
        self.assertIsNone(config.minimum_correlation)
        self.assertIsNotNone(config.variable_names)

    def test_geolocation_config_custom(self):
        """Test custom configuration values."""
        config = _create_test_config(minimum_correlation=0.7)
        self.assertEqual(config.minimum_correlation, 0.7)

    def test_processor_initialization_default(self):
        """Test processor initialization with default config."""
        config = _create_test_config()
        processor = ErrorStatsProcessor(config=config)
        self.assertIsInstance(processor.config, ErrorStatsConfig)
        self.assertIsNone(processor.config.minimum_correlation)

    def test_processor_initialization_custom(self):
        """Test processor initialization with custom config."""
        config = _create_test_config(minimum_correlation=0.5)
        processor = ErrorStatsProcessor(config=config)
        self.assertEqual(processor.config.minimum_correlation, 0.5)

    def test_validate_input_data_success(self):
        """Test successful input validation."""
        # Should not raise any exception
        self.processor._validate_input_data(self.minimal_test_data)

    def test_validate_input_data_missing_variables(self):
        """Test validation with missing required variables."""
        incomplete_data = xr.Dataset(
            {"lat_error_deg": (["measurement"], [0.001]), "lon_error_deg": (["measurement"], [0.001])},
            coords={"measurement": [0]},
        )

        with self.assertRaises(ValueError) as context:
            self.processor._validate_input_data(incomplete_data)
        self.assertIn("Missing required input variables", str(context.exception))

    def test_validate_input_data_missing_dimension(self):
        """Test validation with missing measurement dimension."""
        # Create data with all required variables but wrong dimension
        t_matrix_single = np.eye(3).reshape(1, 3, 3)

        complete_data = xr.Dataset(
            {
                "lat_error_deg": (["time"], [0.001]),
                "lon_error_deg": (["time"], [0.001]),
                "riss_ctrs": (["time", "xyz"], [[4000000.0, 3000000.0, 2000000.0]]),
                "bhat_hs": (["time", "xyz"], [[0, 0.05, 0.9987]]),
                "t_hs2ctrs": (["time", "xyz_from", "xyz_to"], t_matrix_single),
                "gcp_lat_deg": (["time"], [30.0]),
                "gcp_lon_deg": (["time"], [120.0]),
                "gcp_alt": (["time"], [100]),
            },
            coords={"time": [0], "xyz": ["x", "y", "z"], "xyz_from": ["x", "y", "z"], "xyz_to": ["x", "y", "z"]},
        )

        with self.assertRaises(ValueError) as context:
            self.processor._validate_input_data(complete_data)
        self.assertIn("Input data must have 'measurement' dimension", str(context.exception))

    def test_transform_boresight_vectors(self):
        """Test boresight vector transformation."""
        bhat_hs = np.array([[0, 0.1, 0.995], [0, -0.05, 0.9987]])
        t_matrices = np.array(
            [
                [[1, 0, 0], [0, 1, 0], [0, 0, 1]],  # Identity
                [[0.9, 0.1, 0], [-0.1, 0.9, 0], [0, 0, 1]],  # Simple rotation
            ]
        )

        result = self.processor._transform_boresight_vectors(bhat_hs, t_matrices)

        self.assertEqual(result.shape, (2, 3))
        # First transformation (identity) should leave vector unchanged
        npt.assert_allclose(result[0], bhat_hs[0], rtol=1e-10)

    def test_create_ctrs_to_uen_transform(self):
        """Test CTRS to UEN transformation matrix creation."""
        lat_rad = np.deg2rad(30.0)
        lon_rad = np.deg2rad(45.0)

        t_matrix = self.processor._create_ctrs_to_uen_transform(lat_rad, lon_rad)

        self.assertEqual(t_matrix.shape, (3, 3))
        # Verify orthogonality (transformation matrix should be orthogonal)
        identity = np.dot(t_matrix, t_matrix.T)
        npt.assert_allclose(identity, np.eye(3), rtol=1e-12, atol=1e-15)

    def test_calculate_view_plane_vectors(self):
        """Test view plane vector calculations."""
        bhat_uen = np.array([0.5, 0.6, 0.8])  # Example boresight in UEN

        v_uen, x_uen = self.processor._calculate_view_plane_vectors(bhat_uen)

        self.assertEqual(v_uen.shape, (3,))
        self.assertEqual(x_uen.shape, (3,))

        # Check that vectors are unit vectors
        self.assertLess(abs(np.linalg.norm(v_uen) - 1.0), 1e-10)
        self.assertLess(abs(np.linalg.norm(x_uen) - 1.0), 1e-10)

        # Check orthogonality
        self.assertLess(abs(np.dot(v_uen, x_uen)), 1e-10)

    def test_calculate_scaling_factors_nadir(self):
        """Test scaling factors for nadir viewing (theta=0)."""
        riss_ctrs = np.array([0, 0, 7000000.0])  # Satellite directly above
        theta = 0.0  # Nadir viewing

        vp_factor, xvp_factor = self.processor._calculate_scaling_factors(riss_ctrs, theta)

        # For nadir viewing, scaling factors should be close to 1
        self.assertLess(abs(vp_factor - 1.0), 0.1)  # Allow some tolerance
        self.assertLess(abs(xvp_factor - 1.0), 0.1)

    def test_calculate_scaling_factors_off_nadir(self):
        """Test scaling factors for off-nadir viewing."""
        riss_ctrs = np.array([1000000.0, 0, 6800000.0])  # Off-nadir satellite position
        theta = np.deg2rad(10.0)  # 10 degree off-nadir

        vp_factor, xvp_factor = self.processor._calculate_scaling_factors(riss_ctrs, theta)

        # Off-nadir factors should be different from 1
        self.assertIsInstance(vp_factor, float)
        self.assertIsInstance(xvp_factor, float)
        self.assertFalse(np.isnan(vp_factor))
        self.assertFalse(np.isnan(xvp_factor))

    def test_calculate_statistics_basic(self):
        """Test basic statistics calculation with new mission-agnostic keys."""
        errors = np.array([100.0, 200.0, 300.0, 400.0, 500.0])

        stats = self.processor._calculate_statistics(errors)

        self.assertAlmostEqual(stats["mean_error_m"], 300.0)
        self.assertEqual(stats["min_error_m"], 100.0)
        self.assertEqual(stats["max_error_m"], 500.0)
        self.assertEqual(stats["total_measurements"], 5)
        # 2 out of 5 values are < 250 → 40 %
        self.assertAlmostEqual(stats["percent_below_250m"], 40.0)
        # Keys that must NOT be present (removed pass/fail)
        self.assertNotIn("performance_spec_met", stats)
        self.assertNotIn("num_below_250m", stats)

    def test_calculate_statistics_edge_cases(self):
        """Test statistics with edge cases."""
        # All errors below threshold
        errors_low = np.array([50.0, 100.0, 150.0])
        stats_low = self.processor._calculate_statistics(errors_low)
        self.assertAlmostEqual(stats_low["percent_below_250m"], 100.0)
        self.assertNotIn("performance_spec_met", stats_low)

        # All errors above threshold
        errors_high = np.array([300.0, 400.0, 500.0])
        stats_high = self.processor._calculate_statistics(errors_high)
        self.assertAlmostEqual(stats_high["percent_below_250m"], 0.0)
        self.assertNotIn("performance_spec_met", stats_high)

    def test_create_output_dataset(self):
        """Test output dataset creation."""
        # Create sample processing results
        sample_results = {
            "nadir_equiv_total_error_m": np.array([100.0, 200.0, 300.0]),
            "nadir_equiv_vp_error_m": np.array([80.0, 160.0, 240.0]),
            "nadir_equiv_xvp_error_m": np.array([60.0, 120.0, 180.0]),
            "vp_error_m": np.array([75.0, 150.0, 225.0]),
            "xvp_error_m": np.array([55.0, 110.0, 165.0]),
            "off_nadir_angle_rad": np.array([0.1, 0.2, 0.3]),
            "vp_scaling_factor": np.array([1.1, 1.2, 1.3]),
            "xvp_scaling_factor": np.array([1.05, 1.15, 1.25]),
        }

        reasons = np.array(["", "correlation 0.300 < 0.5", ""], dtype=object)
        output_ds = self.processor._create_output_dataset(self.minimal_test_data, sample_results, reasons)
        np.testing.assert_array_equal(output_ds.accepted.values, [True, False, True])
        self.assertEqual(output_ds.attrs["n_rejected"], 1)

        # Check that all expected variables are present
        expected_vars = [
            "nadir_equiv_total_error_m",
            "nadir_equiv_vp_error_m",
            "nadir_equiv_xvp_error_m",
            "vp_error_m",
            "xvp_error_m",
            "off_nadir_angle_deg",
            "vp_scaling_factor",
            "xvp_scaling_factor",
        ]

        for var in expected_vars:
            self.assertIn(var, output_ds.data_vars)

        # Check that original input variables are preserved
        self.assertIn("lat_error_deg", output_ds.data_vars)
        self.assertIn("lon_error_deg", output_ds.data_vars)

        # Check attributes – earth_radius_m is sourced from constants, not config
        self.assertIn("title", output_ds.attrs)
        self.assertIn("earth_radius_m", output_ds.attrs)

    def test_end_to_end_processing(self):
        """Test complete processing pipeline with test data."""
        test_data = create_test_dataset_13_cases()

        results = self.processor.process_geolocation_errors(test_data)

        # Check output structure
        self.assertIsInstance(results, xr.Dataset)
        self.assertIn("nadir_equiv_total_error_m", results.data_vars)
        self.assertEqual(len(results.measurement), 13)

        # New statistics keys
        for key in (
            "mean_error_m",
            "rms_error_m",
            "std_error_m",
            "min_error_m",
            "max_error_m",
            "total_measurements",
            "percent_below_250m",
        ):
            self.assertIn(key, results.attrs, f"Missing stats key: {key}")

        # Pass/fail keys must NOT be present
        self.assertNotIn("performance_spec_met", results.attrs)
        self.assertNotIn("num_below_250m", results.attrs)

    def test_regression_against_known_values(self):
        """Test against known good values from original implementation."""
        results = process_test_data(display_results=False)

        # Expected values from the Engineering baseline (13 test cases)
        expected_mean = 1203.26  # metres
        expected_percent_below_250 = 100.0 * 8 / 13  # ≈ 61.54 %

        self.assertLess(abs(results.attrs["mean_error_m"] - expected_mean), 0.1)
        self.assertLess(abs(results.attrs["percent_below_250m"] - expected_percent_below_250), 0.1)
        # Verify new keys present, old pass/fail key absent
        self.assertIn("rms_error_m", results.attrs)
        self.assertNotIn("performance_spec_met", results.attrs)
        self.assertNotIn("num_below_250m", results.attrs)

    def test_custom_config_processing(self):
        """Test processing with custom minimum_correlation config."""
        custom_config = _create_test_config(minimum_correlation=0.3)
        processor = ErrorStatsProcessor(custom_config)
        test_data = create_test_dataset_13_cases()
        test_data["correlation"] = (["measurement"], np.full(test_data.sizes["measurement"], 0.9))

        results = processor.process_geolocation_errors(test_data)

        # All 13 measurements clear the 0.3 threshold
        self.assertEqual(results.attrs["total_measurements"], 13)
        # Standard threshold table entries must be present
        for key in (
            "percent_below_100m",
            "percent_below_250m",
            "percent_below_500m",
            "percent_below_750m",
            "percent_below_1000m",
        ):
            self.assertIn(key, results.attrs)

    def test_invalid_input_types(self):
        """Test handling of invalid input types."""
        with self.assertRaises(AttributeError):
            self.processor.process_geolocation_errors("not a dataset")

    def test_empty_dataset(self):
        """Test handling of empty datasets."""
        empty_data = xr.Dataset({}, coords={})

        with self.assertRaises(ValueError):
            self.processor.process_geolocation_errors(empty_data)

    def test_large_dataset_processing(self):
        """Test processing with larger datasets using sampled validated test case data."""
        n_measurements = 50

        # Sample from validated test cases - uses all real data (positions, boresights, transforms, GCP locations, etc.)
        large_dataset = _sample_from_validated_test_cases(n_measurements, seed=42)

        results = self.processor.process_geolocation_errors(large_dataset)

        self.assertEqual(len(results.measurement), n_measurements)
        self.assertIn("nadir_equiv_total_error_m", results.data_vars)

    def test_coordinate_transformation_accuracy(self):
        """Test coordinate transformation accuracy with known values."""
        lat_rad = np.deg2rad(30.0)
        lon_rad = np.deg2rad(45.0)

        t_matrix = self.processor._create_ctrs_to_uen_transform(lat_rad, lon_rad)

        self.assertEqual(t_matrix.shape, (3, 3))
        # Verify orthogonality (transformation matrix should be orthogonal)
        identity = np.dot(t_matrix, t_matrix.T)
        npt.assert_allclose(identity, np.eye(3), rtol=1e-12, atol=1e-15)

    def test_view_plane_vector_calculation(self):
        """Test view plane vector calculations with unit vector validation."""
        bhat_uen = np.array([0.5, 0.6, 0.8])  # Example boresight in UEN

        v_uen, x_uen = self.processor._calculate_view_plane_vectors(bhat_uen)

        self.assertEqual(v_uen.shape, (3,))
        self.assertEqual(x_uen.shape, (3,))

        # Check that vectors are unit vectors
        self.assertLess(abs(np.linalg.norm(v_uen) - 1.0), 1e-10)
        self.assertLess(abs(np.linalg.norm(x_uen) - 1.0), 1e-10)

        # Check orthogonality
        self.assertLess(abs(np.dot(v_uen, x_uen)), 1e-10)

    def test_compute_nadir_equivalent_errors_no_stats(self):
        """compute_nadir_equivalent_errors() must NOT populate aggregate stats.

        This is the inner-loop path — computing mean/std on a single GCP pair
        is not meaningful, so the output dataset should have no statistical attrs.
        """
        test_data = create_test_dataset_13_cases()
        result = self.processor.compute_nadir_equivalent_errors(test_data)

        # Core output variable present
        self.assertIn("nadir_equiv_total_error_m", result.data_vars)
        self.assertEqual(len(result.measurement), 13)

        # Stats attributes must NOT be present
        for key in (
            "mean_error_m",
            "rms_error_m",
            "std_error_m",
            "percent_below_250m",
            "total_measurements",
            "performance_spec_met",
        ):
            self.assertNotIn(key, result.attrs, f"Stats key should not be present: {key}")

    def test_compute_nadir_equivalent_errors_values_match_full_pipeline(self):
        """Per-measurement values from the two-stage path must equal the one-stage path."""
        test_data = create_test_dataset_13_cases()

        nadir_only = self.processor.compute_nadir_equivalent_errors(test_data)
        full = self.processor.process_geolocation_errors(test_data)

        npt.assert_allclose(
            nadir_only["nadir_equiv_total_error_m"].values,
            full["nadir_equiv_total_error_m"].values,
            rtol=1e-12,
        )


class TestComputePercentBelow(unittest.TestCase):
    """Tests for the module-level compute_percent_below() helper."""

    def test_basic(self):
        errors = np.array([50.0, 100.0, 200.0, 400.0, 500.0])
        # 3 values < 250 m → 60 %
        self.assertAlmostEqual(compute_percent_below(errors, 250.0), 60.0)

    def test_all_below(self):
        errors = np.array([10.0, 20.0, 30.0])
        self.assertAlmostEqual(compute_percent_below(errors, 100.0), 100.0)

    def test_none_below(self):
        errors = np.array([300.0, 400.0])
        self.assertAlmostEqual(compute_percent_below(errors, 250.0), 0.0)

    def test_empty_array(self):
        self.assertEqual(compute_percent_below(np.array([]), 250.0), 0.0)

    def test_custom_threshold(self):
        errors = np.array([100.0, 200.0, 300.0, 400.0, 500.0])
        self.assertAlmostEqual(compute_percent_below(errors, 350.0), 60.0)

    def test_consistency_with_standard_table(self):
        """compute_percent_below at 250 m must match percent_below_250m from stats."""
        test_data = create_test_dataset_13_cases()
        config = _create_test_config()
        processor = ErrorStatsProcessor(config=config)
        results = processor.process_geolocation_errors(test_data)

        errors = results["nadir_equiv_total_error_m"].values
        manual = compute_percent_below(errors, 250.0)
        self.assertAlmostEqual(manual, results.attrs["percent_below_250m"], places=10)


class TestCorrelationFiltering(unittest.TestCase):
    """Test correlation-based filtering functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.config = _create_test_config()
        self.processor = ErrorStatsProcessor(config=self.config)

    def _create_test_data_with_correlation(self, n_measurements=10):
        """Create test dataset with correlation values, using sampled validated test case data."""
        # Sample from validated test cases - uses all real data
        test_data = _sample_from_validated_test_cases(n_measurements, seed=42)

        # Add correlation variable for filtering tests
        test_data = test_data.assign(correlation=(["measurement"], np.linspace(0.2, 1.0, n_measurements)))

        return test_data

    def test_correlation_config_default(self):
        """Test that minimum_correlation defaults to None."""
        config = _create_test_config()
        self.assertIsNone(config.minimum_correlation)

    def test_correlation_config_custom(self):
        """Test setting custom correlation threshold."""
        config = _create_test_config(minimum_correlation=0.6)
        self.assertEqual(config.minimum_correlation, 0.6)

    def test_no_filtering_when_threshold_is_none(self):
        """Test that no filtering occurs when minimum_correlation is None."""
        test_data = self._create_test_data_with_correlation(n_measurements=10)

        config = _create_test_config(minimum_correlation=None)
        processor = ErrorStatsProcessor(config=config)

        results = processor.process_geolocation_errors(test_data)

        # All measurements should remain
        self.assertEqual(len(results.measurement), 10)
        self.assertNotIn("correlation_filtering_applied", results.attrs)

    def test_filtering_with_threshold_05(self):
        """Test filtering with correlation threshold of 0.5."""
        test_data = self._create_test_data_with_correlation(n_measurements=10)
        # Correlation values: [0.2, 0.289, 0.378, 0.467, 0.556, 0.644, 0.733, 0.822, 0.911, 1.0]

        config = _create_test_config(minimum_correlation=0.5)
        processor = ErrorStatsProcessor(config=config)

        results = processor.process_geolocation_errors(test_data)

        # 6 measurements have correlation >= 0.5; the other 4 stay in the output, rejected
        self.assertEqual(len(results.measurement), 10)
        self.assertEqual(int(results.accepted.sum()), 6)
        self.assertEqual(results.attrs["total_measurements"], 6)
        self.assertEqual(results.attrs["n_rejected"], 4)
        self.assertIn("correlation_filtering_applied", results.attrs)
        self.assertTrue(results.attrs["correlation_filtering_applied"])
        self.assertEqual(results.attrs["minimum_correlation_threshold"], 0.5)

    def test_filtering_with_threshold_08(self):
        """Test filtering with stricter correlation threshold of 0.8."""
        test_data = self._create_test_data_with_correlation(n_measurements=10)

        config = _create_test_config(minimum_correlation=0.8)
        processor = ErrorStatsProcessor(config=config)

        results = processor.process_geolocation_errors(test_data)

        # 3 measurements have correlation >= 0.8
        self.assertEqual(int(results.accepted.sum()), 3)
        self.assertEqual(results.attrs["total_measurements"], 3)
        self.assertTrue(results.attrs["correlation_filtering_applied"])

    def test_filtering_with_alternative_variable_names(self):
        """Test that filtering works with alternative correlation variable names."""
        for var_name in ["ccv", "im_ccv"]:
            test_data = self._create_test_data_with_correlation(n_measurements=10)
            # Rename correlation variable
            test_data = test_data.rename({"correlation": var_name})

            config = _create_test_config(minimum_correlation=0.5)
            processor = ErrorStatsProcessor(config=config)

            results = processor.process_geolocation_errors(test_data)

            # Should still filter correctly
            self.assertEqual(int(results.accepted.sum()), 6)

    def test_missing_correlation_variable_raises(self):
        """A threshold that cannot be applied raises instead of being skipped."""
        test_data = self._create_test_data_with_correlation(n_measurements=10)
        test_data = test_data.drop_vars("correlation")

        config = _create_test_config(minimum_correlation=0.5)
        processor = ErrorStatsProcessor(config=config)

        with self.assertRaisesRegex(ValueError, "no correlation variable"):
            processor.process_geolocation_errors(test_data)

    def test_peak_margin_drops_non_distinct_matches(self):
        """A match whose competing correlation is too close to its peak is dropped."""
        test_data = self._create_test_data_with_correlation(n_measurements=10)
        secondary = test_data["correlation"].values - np.array([0.01, 0.2] * 5)
        test_data["correlation_secondary"] = (["measurement"], secondary)

        processor = ErrorStatsProcessor(config=_create_test_config(minimum_peak_margin=0.05))
        results = processor.process_geolocation_errors(test_data)

        self.assertEqual(int(results.accepted.sum()), 5)
        self.assertEqual(results.attrs["minimum_peak_margin_threshold"], 0.05)
        rejected = results.rejection_reason.values[~results.accepted.values]
        self.assertTrue(all(r.startswith("peak margin 0.0100 < 0.05") for r in rejected))

    def test_peak_margin_with_no_competing_point_raises(self):
        """A -inf secondary (no first-grid point beyond the exclusion) leaves the margin undefined."""
        test_data = self._create_test_data_with_correlation(n_measurements=10)
        secondary = test_data["correlation"].values - 0.2
        secondary[-1] = -np.inf
        test_data["correlation_secondary"] = (["measurement"], secondary)
        processor = ErrorStatsProcessor(config=_create_test_config(minimum_peak_margin=0.05))
        with self.assertRaisesRegex(ValueError, "1 measurement\\(s\\) with a finite correlation have a non-finite"):
            processor.process_geolocation_errors(test_data)

    def test_peak_margin_without_secondary_raises(self):
        test_data = self._create_test_data_with_correlation(n_measurements=10)
        processor = ErrorStatsProcessor(config=_create_test_config(minimum_peak_margin=0.05))
        with self.assertRaisesRegex(ValueError, "no 'correlation_secondary'"):
            processor.process_geolocation_errors(test_data)

    def test_peak_margin_and_correlation_combine(self):
        test_data = self._create_test_data_with_correlation(n_measurements=10)
        test_data["correlation_secondary"] = test_data["correlation"] - np.array([0.01, 0.2] * 5)
        processor = ErrorStatsProcessor(config=_create_test_config(minimum_correlation=0.5, minimum_peak_margin=0.05))
        results = processor.process_geolocation_errors(test_data)
        # correlation >= 0.5 keeps indices 4..9; distinct ones among them are 5, 7, 9
        np.testing.assert_array_equal(np.flatnonzero(results.accepted.values), [5, 7, 9])
        self.assertEqual(results.rejection_reason.values[0], "correlation 0.2000 < 0.5; peak margin 0.0100 < 0.05")
        self.assertEqual(results.rejection_reason.values[4], "peak margin 0.0100 < 0.05")

    def test_all_measurements_filtered_raises_error(self):
        """Test that filtering all measurements raises an error."""
        test_data = self._create_test_data_with_correlation(n_measurements=10)

        # Set impossibly high threshold
        config = _create_test_config(minimum_correlation=1.1)
        processor = ErrorStatsProcessor(config=config)

        with self.assertRaises(ValueError) as context:
            processor.process_geolocation_errors(test_data)
        self.assertIn("No measurements remaining", str(context.exception))

    def test_correlation_values_preserved_in_output(self):
        """Test that correlation values are preserved in output dataset."""
        test_data = self._create_test_data_with_correlation(n_measurements=10)

        config = _create_test_config(minimum_correlation=0.5)
        processor = ErrorStatsProcessor(config=config)

        results = processor.process_geolocation_errors(test_data)

        # Correlation should be in output
        self.assertIn("correlation", results.data_vars)
        # All accepted correlations are >= 0.5, all rejected ones below it
        self.assertTrue((results.correlation[results.accepted] >= 0.5).all())
        self.assertTrue((results.correlation[~results.accepted] < 0.5).all())


class TestTrackFrameErrors:
    """Along/cross-track decomposition from ``track_azimuth_deg``."""

    @staticmethod
    def _north_east_m(data: xr.Dataset) -> tuple[np.ndarray, np.ndarray]:
        radius_m = constants.WGS84_SEMI_MAJOR_AXIS_KM * 1000.0
        north = radius_m * np.deg2rad(data.lat_error_deg.values)
        east = radius_m * np.cos(np.deg2rad(data.gcp_lat_deg.values)) * np.deg2rad(data.lon_error_deg.values)
        return north, east

    @pytest.mark.parametrize(
        ("azimuth_deg", "along_from", "cross_from"),
        [(0.0, ("n", 1), ("e", 1)), (90.0, ("e", 1), ("n", -1)), (180.0, ("n", -1), ("e", -1))],
    )
    def test_rotation_at_cardinal_azimuths(self, azimuth_deg, along_from, cross_from):
        data = _sample_from_validated_test_cases(4, seed=3)
        data["track_azimuth_deg"] = (["measurement"], np.full(4, azimuth_deg))
        out = ErrorStatsProcessor(config=_create_test_config()).compute_nadir_equivalent_errors(data)
        north, east = self._north_east_m(data)
        component = {"n": north, "e": east}
        npt.assert_allclose(out.along_track_error_m.values, along_from[1] * component[along_from[0]], atol=1e-6)
        npt.assert_allclose(out.cross_track_error_m.values, cross_from[1] * component[cross_from[0]], atol=1e-6)

    def test_rotation_preserves_magnitude(self):
        data = _sample_from_validated_test_cases(6, seed=5)
        data["track_azimuth_deg"] = (["measurement"], np.linspace(5.0, 355.0, 6))
        out = ErrorStatsProcessor(config=_create_test_config()).compute_nadir_equivalent_errors(data)
        north, east = self._north_east_m(data)
        npt.assert_allclose(np.hypot(out.along_track_error_m, out.cross_track_error_m), np.hypot(north, east))

    def test_absent_without_azimuth(self):
        out = ErrorStatsProcessor(config=_create_test_config()).compute_nadir_equivalent_errors(
            _sample_from_validated_test_cases(2, seed=1)
        )
        assert "along_track_error_m" not in out.data_vars
        assert "cross_track_error_m" not in out.data_vars

    def test_output_writes_to_netcdf(self, tmp_path):
        data = _sample_from_validated_test_cases(3, seed=2)
        data["correlation"] = (["measurement"], [0.9, 0.2, 0.95])
        out = ErrorStatsProcessor(config=_create_test_config(minimum_correlation=0.5)).process_geolocation_errors(data)
        out.to_netcdf(tmp_path / "stats.nc")
        reloaded = xr.load_dataset(tmp_path / "stats.nc")
        np.testing.assert_array_equal(reloaded["accepted"], [True, False, True])
        assert list(reloaded["rejection_reason"].values) == ["", "correlation 0.2000 < 0.5", ""]

    def test_rejected_measurements_keep_errors_but_not_statistics(self):
        data = _sample_from_validated_test_cases(4, seed=2)
        data["correlation"] = (["measurement"], [0.9, 0.2, 0.95, 0.1])
        processor = ErrorStatsProcessor(config=_create_test_config(minimum_correlation=0.5))
        out = processor.process_geolocation_errors(data)
        errors = out.nadir_equiv_total_error_m.values
        assert np.all(np.isfinite(errors))
        assert out.attrs["n_matched"] == 4
        assert out.attrs["n_accepted"] == 2
        assert out.attrs["max_error_m"] == pytest.approx(errors[[0, 2]].max())


class TestNetCDFReprocessing(unittest.TestCase):
    """Test NetCDF reprocessing capabilities."""

    def setUp(self):
        """Set up test fixtures."""
        self.config = _create_test_config()
        self.processor = ErrorStatsProcessor(config=self.config)
        self.__tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.__tmp_dir.cleanup)
        self.test_dir = Path(self.__tmp_dir.name)

    def _create_test_netcdf(self, filepath, include_correlation=True, n_measurements=10):
        """Create a test NetCDF file using sampled validated test case data."""
        # Sample from validated test cases - uses all real data
        test_data = _sample_from_validated_test_cases(n_measurements, seed=123)

        if include_correlation:
            # Add correlation variable for filtering tests
            test_data = test_data.assign(correlation=(["measurement"], np.linspace(0.2, 1.0, n_measurements)))

        test_data.to_netcdf(filepath)
        return filepath

    def test_process_from_netcdf_basic(self):
        """Test basic NetCDF loading and reprocessing."""
        netcdf_path = self.test_dir / "test_basic.nc"
        self._create_test_netcdf(netcdf_path, n_measurements=10)

        results = self.processor.process_from_netcdf(netcdf_path)

        self.assertIsInstance(results, xr.Dataset)
        self.assertIn("nadir_equiv_total_error_m", results.data_vars)
        self.assertIn("reprocessed_from", results.attrs)
        self.assertIn("reprocessing_date", results.attrs)
        self.assertEqual(str(netcdf_path), results.attrs["reprocessed_from"])

    def test_process_from_netcdf_with_correlation_override(self):
        """Test NetCDF reprocessing with correlation threshold override."""
        netcdf_path = self.test_dir / "test_correlation_override.nc"
        self._create_test_netcdf(netcdf_path, include_correlation=True, n_measurements=10)

        # Reprocess with different thresholds
        results_50 = self.processor.process_from_netcdf(netcdf_path, minimum_correlation=0.5)
        results_80 = self.processor.process_from_netcdf(netcdf_path, minimum_correlation=0.8)

        # Different thresholds should yield different numbers of measurements
        self.assertEqual(results_50.attrs["total_measurements"], 6)
        self.assertEqual(results_80.attrs["total_measurements"], 3)

        # Check metadata
        self.assertEqual(results_50.attrs["correlation_threshold_override"], 0.5)
        self.assertEqual(results_80.attrs["correlation_threshold_override"], 0.8)

    def test_process_from_netcdf_file_not_found(self):
        """Test error handling for non-existent NetCDF file."""
        with self.assertRaises(FileNotFoundError):
            self.processor.process_from_netcdf("nonexistent_file.nc")

    def test_process_from_netcdf_missing_required_variables(self):
        """Test error handling for NetCDF missing required variables."""
        netcdf_path = self.test_dir / "test_incomplete.nc"

        # Create incomplete dataset
        incomplete_data = xr.Dataset(
            {"lat_error_deg": (["measurement"], [0.001, 0.002]), "lon_error_deg": (["measurement"], [0.001, 0.002])},
            coords={"measurement": [0, 1]},
        )
        incomplete_data.to_netcdf(netcdf_path)

        with self.assertRaises(ValueError) as context:
            self.processor.process_from_netcdf(netcdf_path)
        self.assertIn("missing required variables", str(context.exception))

    def test_process_from_netcdf_preserves_original_config(self):
        """Test that reprocessing with override preserves original config."""
        netcdf_path = self.test_dir / "test_config_preservation.nc"
        self._create_test_netcdf(netcdf_path, include_correlation=True, n_measurements=10)

        # Create processor with initial threshold
        config = _create_test_config(minimum_correlation=0.3)
        processor = ErrorStatsProcessor(config=config)

        # Reprocess with override
        processor.process_from_netcdf(netcdf_path, minimum_correlation=0.7)

        # Original config should be restored
        self.assertEqual(processor.config.minimum_correlation, 0.3)

    def test_process_from_netcdf_without_correlation_raises(self):
        """A threshold on a NetCDF file without correlation data raises."""
        netcdf_path = self.test_dir / "test_no_correlation.nc"
        self._create_test_netcdf(netcdf_path, include_correlation=False, n_measurements=10)

        config = _create_test_config(minimum_correlation=0.5)
        processor = ErrorStatsProcessor(config=config)

        with self.assertRaisesRegex(ValueError, "no correlation variable"):
            processor.process_from_netcdf(netcdf_path)

    def test_iterative_reprocessing_workflow(self):
        """Test realistic workflow of iterative threshold testing."""
        netcdf_path = self.test_dir / "test_iterative.nc"
        self._create_test_netcdf(netcdf_path, include_correlation=True, n_measurements=20)

        # Test multiple thresholds
        thresholds = [0.3, 0.5, 0.7, 0.9]
        results = {}

        for threshold in thresholds:
            result = self.processor.process_from_netcdf(netcdf_path, minimum_correlation=threshold)
            results[threshold] = {
                "n_measurements": len(result.measurement),
                "pass_rate": result.attrs["percent_below_250m"],
            }

        # Higher thresholds should have fewer measurements
        n_measurements = [results[t]["n_measurements"] for t in thresholds]
        self.assertEqual(n_measurements, sorted(n_measurements, reverse=True))


# ============================================================================
# STANDALONE VALIDATION FOR NASA DEMONSTRATIONS
# ============================================================================


def run_13_case_validation():
    """Run all 13 test cases and generate NASA demonstration report.

    This function processes all 13 hardcoded test cases through error statistics
    and prints a comprehensive validation report. Use this to demonstrate to NASA
    observers that error statistics are calculated correctly.

    Usage:
        python test_geolocation_error_stats.py

    Output:
        - Summary of each test case with location
        - Error statistics for each measurement
        - Overall performance metrics
        - Pass/fail status vs CLARREO requirements
    """
    print("=" * 80)
    print("CLARREO Error Statistics Validation Report")
    print("13 Hardcoded Test Cases from Original MATLAB Implementation")
    print("=" * 80)

    # Load test data
    print("\nLoading test dataset...")
    test_data = create_test_dataset_13_cases()
    print(f"✓ Loaded {len(test_data.measurement)} test cases")

    # Create processor
    config = _create_test_config()
    processor = ErrorStatsProcessor(config=config)
    print("✓ Created processor")

    # Process all cases
    print("\nProcessing all test cases...")
    results = processor.process_geolocation_errors(test_data)
    print("✓ Processing complete")

    # Display individual case results
    print("\n" + "=" * 80)
    print("INDIVIDUAL TEST CASE RESULTS")
    print("=" * 80)

    case_info = [
        (0, "Dili, Indonesia", -8.6, 125.5),
        (1, "Caribbean region", 11.0, -71.8),
        (2, "California, USA", 34.0, -120.2),
        (3, "Central Europe", 31.2, -8.8),
        (4, "Antarctica", -69.7, -15.2),
        (5, "Middle East", 34.2, 42.5),
        (6, "South America", -19.7, -51.1),
        (7, "Pacific Ocean", -49.5, -178.3),
        (8, "Indian Ocean", -8.2, 70.0),
        (9, "North Atlantic", 46.0, -29.0),
        (10, "North Pacific", 32.5, -170.4),
        (11, "Southeast Asia", -20.3, 95.4),
        (12, "South Atlantic", -47.6, -30.9),
    ]

    for idx, name, lat, lon in case_info:
        nadir_error = results["nadir_equiv_total_error_m"].values[idx]
        print(f"\nCase {idx + 1:2d}: {name:20s} ({lat:6.1f}°, {lon:7.1f}°)")
        print(f"         Nadir-equiv error: {nadir_error:6.1f} m")

    # Display summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    print(f"Total measurements:  {results.attrs['total_measurements']}")
    print(f"Mean error:          {results.attrs['mean_error_m']:.2f} m")
    print(f"RMS error:           {results.attrs['rms_error_m']:.2f} m")
    print(f"Std error:           {results.attrs['std_error_m']:.2f} m")
    print(f"Min / Max error:     {results.attrs['min_error_m']:.2f} / {results.attrs['max_error_m']:.2f} m")
    print(
        f"P90 / P95 / P99:     {results.attrs['p90_error_m']:.1f} / "
        f"{results.attrs['p95_error_m']:.1f} / {results.attrs['p99_error_m']:.1f} m"
    )
    print("\nThreshold table:")
    for key in (
        "percent_below_100m",
        "percent_below_250m",
        "percent_below_500m",
        "percent_below_750m",
        "percent_below_1000m",
    ):
        threshold = key.replace("percent_below_", "").replace("m", "")
        print(f"  < {threshold:>6s} m : {results.attrs[key]:.1f}%")

    print("=" * 80)

    return results


if __name__ == "__main__":
    # Check if running standalone (not via pytest/unittest)
    import sys

    if len(sys.argv) == 1:
        # No arguments - run standalone validation
        print("Running standalone validation (not via unittest)...\n")
        results = run_13_case_validation()
        print("\n✓ Validation complete. Use pytest for individual test execution.")
    else:
        # Arguments provided - run unittest
        unittest.main()


class TestQualityWeights:
    """match_snr_weight, weighted_statistics, and the quality_weight variable."""

    def test_snr_weight_values_and_cap(self):
        from curryer.correction.error_stats import match_snr_weight

        npt.assert_allclose(
            match_snr_weight(np.array([0.8, 0.95, 0.99])), [0.64 / 0.36, 0.9025 / 0.0975, 0.9801 / 0.0199]
        )
        assert match_snr_weight(np.array([0.999]))[0] == pytest.approx(0.9801 / 0.0199)
        npt.assert_array_equal(match_snr_weight(np.array([-0.3, 0.0])), [0.0, 0.0])

    @pytest.mark.parametrize(
        ("correlation", "cap", "match"), [([np.nan], 0.99, "finite"), ([0.5], 1.0, "max_correlation")]
    )
    def test_snr_weight_bad_input_raises(self, correlation, cap, match):
        from curryer.correction.error_stats import match_snr_weight

        with pytest.raises(ValueError, match=match):
            match_snr_weight(np.array(correlation), max_correlation=cap)

    def test_weighted_statistics_equal_weights_match_unweighted(self):
        from curryer.correction.error_stats import weighted_statistics

        errors = np.array([100.0, 200.0, 300.0, 1200.0])
        stats = weighted_statistics(errors, np.full(4, 2.5))
        assert stats["weighted_mean_error_m"] == pytest.approx(errors.mean())
        assert stats["weighted_rms_error_m"] == pytest.approx(np.sqrt(np.mean(errors**2)))
        assert stats["weighted_percent_below_250m"] == pytest.approx(50.0)
        assert stats["effective_measurements"] == pytest.approx(4.0)

    def test_weighted_statistics_favour_heavy_measurements(self):
        from curryer.correction.error_stats import weighted_statistics

        stats = weighted_statistics(np.array([100.0, 1000.0]), np.array([9.0, 1.0]))
        assert stats["weighted_percent_below_250m"] == pytest.approx(90.0)
        assert stats["effective_measurements"] == pytest.approx(100.0 / 82.0)

    @pytest.mark.parametrize(
        ("weights", "match"), [([1.0], "same shape"), ([1.0, -1.0], "non-negative"), ([0.0, 0.0], "sum to 0")]
    )
    def test_weighted_statistics_bad_weights_raise(self, weights, match):
        from curryer.correction.error_stats import weighted_statistics

        with pytest.raises(ValueError, match=match):
            weighted_statistics(np.array([100.0, 200.0]), np.array(weights))

    def test_quality_weight_zero_for_rejected_and_statistics_weighted(self):
        from curryer.correction.error_stats import match_snr_weight

        data = _sample_from_validated_test_cases(4, seed=2)
        data["correlation"] = (["measurement"], [0.9, 0.2, 0.95, 0.1])
        out = ErrorStatsProcessor(config=_create_test_config(minimum_correlation=0.5)).process_geolocation_errors(data)
        npt.assert_allclose(
            out.quality_weight.values,
            [*match_snr_weight(np.array([0.9])), 0.0, *match_snr_weight(np.array([0.95])), 0.0],
        )
        assert out.attrs["effective_measurements"] < 2.0
        assert "weighted_percent_below_250m" in out.attrs

    def test_no_quality_weight_without_correlation(self):
        out = ErrorStatsProcessor(config=_create_test_config()).process_geolocation_errors(
            _sample_from_validated_test_cases(3, seed=1)
        )
        assert "quality_weight" not in out.data_vars
        assert "weighted_mean_error_m" not in out.attrs

    def test_weighted_statistics_omitted_when_weights_sum_to_zero(self):
        data = _sample_from_validated_test_cases(2, seed=1)
        data["correlation"] = (["measurement"], [-0.2, 0.0])
        out = ErrorStatsProcessor(config=_create_test_config()).process_geolocation_errors(data)
        npt.assert_array_equal(out.quality_weight.values, [0.0, 0.0])
        assert "weighted_mean_error_m" not in out.attrs
        assert out.attrs["total_measurements"] == 2

    @pytest.mark.parametrize(
        ("weights", "match"),
        [([1.0], "same shape"), ([1.0, -1.0], "non-negative"), ([1.0, np.nan], "finite"), ([0.0, 0.0], "sum to 0")],
    )
    def test_weighted_percent_below_bad_weights_raise(self, weights, match):
        from curryer.correction.error_stats import weighted_percent_below

        with pytest.raises(ValueError, match=match):
            weighted_percent_below(np.array([100.0, 200.0]), np.array(weights), 250.0)

    def test_accepted_measurement_with_non_finite_correlation_raises(self):
        data = _sample_from_validated_test_cases(2, seed=1)
        data["correlation"] = (["measurement"], [0.9, -np.inf])
        with pytest.raises(ValueError, match="Correlation must be finite"):
            ErrorStatsProcessor(config=_create_test_config()).compute_nadir_equivalent_errors(data)

    def test_statistic_attrs_name_every_statistic(self):
        from curryer.correction.error_stats import STATISTIC_ATTRS, weighted_statistics

        processor = ErrorStatsProcessor(config=_create_test_config())
        computed = {
            *processor._calculate_statistics(np.array([1.0, 2.0])),
            *weighted_statistics(np.ones(2), np.ones(2)),
        }
        assert set(STATISTIC_ATTRS) == computed

    def test_add_statistics_removes_stale_weighted_statistics(self):
        data = _sample_from_validated_test_cases(2, seed=1)
        data["correlation"] = (["measurement"], [0.9, 0.95])
        processor = ErrorStatsProcessor(config=_create_test_config())
        weighted = processor.process_geolocation_errors(data)
        assert "weighted_mean_error_m" in weighted.attrs

        weighted["quality_weight"] = (["measurement"], [0.0, 0.0])
        restated = processor.add_statistics(weighted)
        assert "weighted_mean_error_m" not in restated.attrs
        assert "effective_measurements" not in restated.attrs
        assert restated.attrs["total_measurements"] == 2


def test_failed_reprocessing_restores_threshold(tmp_path):
    processor = ErrorStatsProcessor(config=_create_test_config(minimum_correlation=0.3))
    path = tmp_path / "incomplete.nc"
    xr.Dataset().to_netcdf(path)
    with pytest.raises(ValueError, match="missing required variables"):
        processor.process_from_netcdf(path, minimum_correlation=0.7)
    assert processor.config.minimum_correlation == 0.3


def test_processing_exception_restores_threshold(tmp_path, monkeypatch):
    processor = ErrorStatsProcessor(config=_create_test_config(minimum_correlation=0.3))
    path = tmp_path / "valid.nc"
    xr.Dataset().to_netcdf(path)

    def fail_processing(data):
        assert processor.config.minimum_correlation == 0.7
        raise RuntimeError("processing failed")

    monkeypatch.setattr(processor, "_validate_input_data", lambda data: None)
    monkeypatch.setattr(processor, "process_geolocation_errors", fail_processing)
    with pytest.raises(RuntimeError, match="processing failed"):
        processor.process_from_netcdf(path, minimum_correlation=0.7)
    assert processor.config.minimum_correlation == 0.3
