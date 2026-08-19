"""kernels.manager serializability and end-to-end - Unit test

@author: Matthew Maclay
"""

import datetime
import gc
import logging
import pickle
import re
import tempfile
import unittest
from pathlib import Path

import responses

import curryer
from curryer import spicierpy, utils
from curryer.kernels import coverage, manager
from curryer.spicierpy import ext

logger = logging.getLogger(__name__)
utils.enable_logging(extra_loggers=[__name__])

PACKAGE_DIR = Path(curryer.__file__).parent
REPO_DIR = PACKAGE_DIR.parent
# The full generic set lives at the repo root; the packaged copy under
# PACKAGE_DIR carries only the leapsecond kernel (the wheel fallback).
GENERIC_DIR = REPO_DIR / "data" / "generic"
CLARREO_DIR = REPO_DIR / "data" / "clarreo"
SPK_CONFIG = CLARREO_DIR / "cprs_base_v01.fixed_offset.spk.json"
METAKERNEL = CLARREO_DIR / "cprs_v01.kernels.tm.json"

TEXT_PCK_CONTENT = b"KPL/PCK\n\n\\begindata\nBODY399_TEST_VALUE = ( 1.0 )\n\\begintext\n"

STATIC_TARGET = "CPRS_BASE"
BODY_GRANULE = -999501

CONSTRUCTOR_PARAMS = (
    "generic_kernel_dir",
    "naif_url",
    "static_config_paths",
    "metakernel_path",
    "mission_dir",
    "earth_orientation",
    "use_test_naif_url",
    "cache_dir",
    "temp_dir",
    "cache_timeout",
    "clear_pool_on_teardown",
)


class _ManagerFixture:
    """Shared fixture: a populated generic dir, a granule SPK, and a manager."""

    def setUp(self):
        self.__tmp_dir = tempfile.TemporaryDirectory(prefix="/tmp/")
        self.addCleanup(self.__tmp_dir.cleanup)
        self.addCleanup(spicierpy.kclear)
        self.tmp_dir = Path(self.__tmp_dir.name)
        self.cache_dir = self.tmp_dir / "cache"

        # One directory serves the NAIF tier's local lookup and the
        # metakernel's sds_dir: link the repo's generic kernels in beside the
        # two synthetic ones the NAIF patterns expect.
        self.generic_dir = self.tmp_dir / "generic"
        self.generic_dir.mkdir()
        for fn in GENERIC_DIR.iterdir():
            if fn.is_file():
                (self.generic_dir / fn.name).symlink_to(fn)
        self._write_spk(self.generic_dir / "de440s.bsp", body=301)
        (self.generic_dir / "pck00011.tpc").write_bytes(TEXT_PCK_CONTENT)

        self.granule_spk = self._write_spk(self.tmp_dir / "granule.bsp", body=BODY_GRANULE)

    @staticmethod
    def _write_spk(filename, body=301, first=0.0, last=86400.0):
        handle = spicierpy.spkopn(str(filename), "test-spk", 0)
        states = [[0.0] * 6 for _ in range(2)]
        spicierpy.spkw08(handle, body, 399, "J2000", first, last, "testseg", 1, 2, states, first, last - first)
        spicierpy.spkcls(handle)
        return filename

    def _manager(self, **kwargs):
        kwargs.setdefault("generic_kernel_dir", self.generic_dir)
        kwargs.setdefault("earth_orientation", "none")
        kwargs.setdefault("cache_dir", self.cache_dir)
        kwargs.setdefault("static_config_paths", [SPK_CONFIG])
        kwargs.setdefault("metakernel_path", METAKERNEL)
        kwargs.setdefault("mission_dir", CLARREO_DIR)
        return manager.KernelManager(**kwargs)

    @staticmethod
    def _pool_files():
        return {rec.file for rec in ext.loaded_kernels()}


class ManagerSerializationTestCase(_ManagerFixture, unittest.TestCase):
    def test_pickle_round_trip_preserves_the_configuration(self):
        mgr = self._manager(
            naif_url="https://mirror.example.edu/naif/",
            earth_orientation="predict",
            use_test_naif_url=True,
            temp_dir=self.tmp_dir,
            cache_timeout=datetime.timedelta(hours=6),
            clear_pool_on_teardown=True,
        )
        copied = pickle.loads(pickle.dumps(mgr))

        for param in CONSTRUCTOR_PARAMS:
            self.assertEqual(getattr(mgr, param), getattr(copied, param), f"{param} did not survive the round trip")

    @responses.activate
    def test_pickling_a_loaded_manager_drops_live_state(self):
        with self._manager() as mgr:
            mgr.load_dynamic_kernels([self.granule_spk])
            self.assertTrue(mgr.loaded)

            copied = pickle.loads(pickle.dumps(mgr))
            self.assertEqual([], copied.loaded)
            self.assertIsNone(copied._loaded_kernels)
            self.assertIsNone(copied._naif_kernel_files)
            self.assertIsNone(copied._static_kernel_files)
            self.assertIsNone(copied._dynamic_kernel_files)

            # A copied load-kernel handle would unload the original's kernels
            # when it was collected. Verify the original is still furnished.
            del copied
            gc.collect()
            mgr.ensure_furnished()

    @responses.activate
    def test_an_unpickled_manager_furnishes_for_itself(self):
        configured = self._manager(static_config_paths=[], metakernel_path=None, mission_dir=None)
        worker = pickle.loads(pickle.dumps(configured))
        self.addCleanup(worker.unload)

        worker.load_naif_kernels()
        self.assertIn(str(self.generic_dir / "naif0012.tls"), worker.loaded)
        worker.ensure_furnished()

    def test_curryer_imports_no_parallelization_framework(self):
        # The serializability contract exists so downstream can parallelize;
        # curryer itself must never depend on how they do it.
        pattern = re.compile(r"^\s*(?:import|from)\s+(?:dask|distributed)\b", re.MULTILINE)
        offenders = sorted(
            str(path.relative_to(PACKAGE_DIR))
            for path in PACKAGE_DIR.rglob("*.py")
            if pattern.search(path.read_text(encoding="utf-8"))
        )
        self.assertEqual([], offenders)


class ManagerEndToEndTestCase(_ManagerFixture, unittest.TestCase):
    @responses.activate
    def test_all_tiers_then_coverage_then_teardown(self):
        # responses is active with nothing registered: any reach for the
        # network fails here instead of silently succeeding.
        outside = self._write_spk(self.tmp_dir / "outside.bsp", body=-999502)
        spicierpy.furnsh(str(outside))
        self.addCleanup(spicierpy.unload, str(outside))

        with self._manager() as mgr:
            mgr.load_naif_kernels()
            mgr.load_static_kernels()
            mgr.load_dynamic_kernels([self.granule_spk])

            # Every tier furnished, in tier order.
            self.assertTrue(mgr._naif_kernel_files)
            self.assertTrue(any("cprs_base_v01" in fn for fn in mgr._static_kernel_files))
            self.assertEqual((str(self.granule_spk),), mgr._dynamic_kernel_files)
            self.assertIn(str(self.granule_spk), mgr.loaded[-1])

            mgr.ensure_furnished()

            targets = [STATIC_TARGET, BODY_GRANULE]
            report = mgr.describe_loaded(targets=targets, include_extras=True)
            self.assertEqual(2, len(report.coverage))
            for entry in report.coverage:
                self.assertTrue(entry.windows, f"No coverage resolved for {entry.target}")
            # Membership, not equality: the pool is process-global and other tests may
            # leave their own kernels furnished.
            self.assertIn(str(outside), report.extras)
            self.assertFalse(set(mgr.loaded) & set(report.extras), "Own kernels must never be extras")
            self.assertEqual((), report.missing)

            windows = coverage.valid_window(targets, kernels=mgr._coverage_scope())
            self.assertTrue(windows, "Static and dynamic coverage should overlap")
            start, stop = windows[0]
            mgr.ensure_furnished(targets=targets, start=start, stop=stop)

            mine = set(mgr.loaded)
            self.assertTrue(mine)

        # Targeted teardown: every kernel this manager furnished is gone, and the
        # outsider's kernel is untouched.
        remaining = self._pool_files()
        self.assertIn(str(outside), remaining)
        self.assertFalse(mine & remaining, "Targeted teardown left this manager's kernels furnished")


if __name__ == "__main__":
    unittest.main()
