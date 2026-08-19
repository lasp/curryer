"""kernels.manager furnish verification and diagnostics - Unit test

@author: Matthew Maclay
"""

import logging
import shutil
import tempfile
import unittest
import warnings
from pathlib import Path

from curryer import spicierpy, utils
from curryer.kernels import coverage, manager
from curryer.spicierpy import ext

logger = logging.getLogger(__name__)
utils.enable_logging(extra_loggers=[__name__])

GENERIC_DIR = Path(manager.__file__).parents[2] / "data" / "generic"
LSK_NAME = "naif0012.tls"
TEXT_PCK_CONTENT = b"KPL/PCK\n\n\\begindata\nBODY399_TEST_VALUE = ( 1.0 )\n\\begintext\n"

BODY_GRANULE = -999301
BODY_GRANULE_NAME = "TEST_GRANULE_SC"
BODY_UNCOVERED = -999399


class ManagerDiagnosticsTestCase(unittest.TestCase):
    def setUp(self):
        self.__tmp_dir = tempfile.TemporaryDirectory(prefix="/tmp/")
        self.addCleanup(self.__tmp_dir.cleanup)
        self.addCleanup(spicierpy.kclear)
        self.tmp_dir = Path(self.__tmp_dir.name)
        self.cache_dir = self.tmp_dir / "cache"

        # Local generic set so the base tiers never touch the network. The LSK
        # and text PCK are here on purpose: they must stay out of any coverage
        # query, which would otherwise warn on every call.
        self.generic_dir = self.tmp_dir / "generic"
        self.generic_dir.mkdir()
        shutil.copy2(GENERIC_DIR / LSK_NAME, self.generic_dir)
        self._write_spk(self.generic_dir / "de440s.bsp", body=301)
        (self.generic_dir / "pck00011.tpc").write_bytes(TEXT_PCK_CONTENT)

        self.granule_spk = self._write_spk(self.tmp_dir / "granule.bsp", body=BODY_GRANULE)
        self.outsider_spk = self._write_spk(self.tmp_dir / "outsider.bsp", body=-999401)
        spicierpy.boddef(BODY_GRANULE_NAME, BODY_GRANULE)

    @staticmethod
    def _write_spk(filename, body=301, first=0.0, last=86400.0):
        handle = spicierpy.spkopn(str(filename), "test-spk", 0)
        states = [[0.0] * 6 for _ in range(2)]
        spicierpy.spkw08(handle, body, 399, "J2000", first, last, "testseg", 1, 2, states, first, last - first)
        spicierpy.spkcls(handle)
        return filename

    def _loaded_manager(self):
        mgr = manager.KernelManager(
            generic_kernel_dir=self.generic_dir,
            earth_orientation="none",
            cache_dir=self.cache_dir,
        )
        self.addCleanup(mgr.unload)
        mgr.load_dynamic_kernels([self.granule_spk])
        return mgr

    def _granule_window(self, mgr):
        (window,) = mgr.describe_loaded(targets=BODY_GRANULE).coverage[0].windows
        return window

    def test_ensure_furnished_passes_after_a_load(self):
        mgr = self._loaded_manager()
        mgr.ensure_furnished()

    def test_ensure_furnished_without_a_load_raises(self):
        mgr = manager.KernelManager()
        with self.assertRaises(RuntimeError) as context:
            mgr.ensure_furnished()
        self.assertIn("furnished no kernels", str(context.exception))

    def test_ensure_furnished_detects_a_cleared_pool(self):
        mgr = self._loaded_manager()
        expected = len(mgr.loaded)
        spicierpy.kclear()

        with self.assertRaises(RuntimeError) as context:
            mgr.ensure_furnished()
        message = str(context.exception)
        self.assertIn(f"{expected} of this manager's {expected} kernels", message)
        self.assertIn(str(self.granule_spk), message)

    def test_other_users_kernels_are_not_a_problem(self):
        mgr = self._loaded_manager()
        spicierpy.furnsh(str(self.outsider_spk))
        self.addCleanup(spicierpy.unload, str(self.outsider_spk))

        # Silence is the contract: extras are neither an error nor a warning.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            mgr.ensure_furnished()

    def test_covered_window_passes_without_warning(self):
        mgr = self._loaded_manager()
        start, stop = self._granule_window(mgr)

        # Text kernels leaking into the coverage scope would warn here.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            mgr.ensure_furnished(targets=[BODY_GRANULE], start=start, stop=stop)

    def test_uncovered_window_raises(self):
        mgr = self._loaded_manager()
        start, stop = self._granule_window(mgr)

        with self.assertRaises(ValueError) as context:
            mgr.ensure_furnished(targets=[BODY_GRANULE], start=start, stop=stop + 10_000_000)
        self.assertIn("not fully covered", str(context.exception))

    def test_target_without_any_coverage_raises(self):
        mgr = self._loaded_manager()
        with self.assertRaises(ValueError):
            mgr.ensure_furnished(targets=[BODY_UNCOVERED])

    def test_bare_target_is_not_iterated_character_by_character(self):
        mgr = self._loaded_manager()
        start, stop = self._granule_window(mgr)
        mgr.ensure_furnished(targets=BODY_GRANULE_NAME, start=start, stop=stop)

    def test_window_without_targets_raises(self):
        mgr = self._loaded_manager()
        with self.assertRaises(ValueError) as context:
            mgr.ensure_furnished(start=0, stop=1)
        self.assertIn("needs `targets`", str(context.exception))

    def test_half_a_window_raises(self):
        mgr = self._loaded_manager()
        with self.assertRaises(ValueError) as context:
            mgr.ensure_furnished(targets=[BODY_GRANULE], start=0)
        self.assertIn("both `start` and `stop`", str(context.exception))

    def test_describe_loaded_reports_each_tier(self):
        mgr = self._loaded_manager()
        report = mgr.describe_loaded()

        self.assertIn(str(self.generic_dir / LSK_NAME), report.naif)
        self.assertEqual((), report.static)
        self.assertEqual((str(self.granule_spk),), report.dynamic)
        self.assertEqual((), report.missing)

    def test_describe_loaded_extras_are_opt_in(self):
        mgr = self._loaded_manager()
        spicierpy.furnsh(str(self.outsider_spk))
        self.addCleanup(spicierpy.unload, str(self.outsider_spk))

        self.assertEqual((), mgr.describe_loaded().extras)
        self.assertEqual((str(self.outsider_spk),), mgr.describe_loaded(include_extras=True).extras)

    def test_describe_loaded_reports_missing_after_a_clear(self):
        mgr = self._loaded_manager()
        expected = tuple(mgr.loaded)
        spicierpy.kclear()

        self.assertEqual(expected, mgr.describe_loaded().missing)

    def test_describe_loaded_coverage_is_scoped_to_this_manager(self):
        mgr = self._loaded_manager()
        spicierpy.furnsh(str(self.outsider_spk))
        self.addCleanup(spicierpy.unload, str(self.outsider_spk))

        (granule,) = mgr.describe_loaded(targets=BODY_GRANULE).coverage
        self.assertEqual((str(self.granule_spk),), granule.kernels)
        self.assertTrue(granule.windows)

    def test_describe_loaded_skips_coverage_without_targets(self):
        mgr = self._loaded_manager()
        self.assertEqual((), mgr.describe_loaded().coverage)

    def test_coverage_scope_excludes_text_kernels(self):
        mgr = self._loaded_manager()
        scope = mgr._coverage_scope()

        self.assertIn(str(self.granule_spk), scope)
        self.assertNotIn(str(self.generic_dir / LSK_NAME), scope)
        self.assertNotIn(str(self.generic_dir / "pck00011.tpc"), scope)
        self.assertTrue(set(scope).issubset(set(mgr.loaded)))
        scoped_types = {rec.ktype for rec in ext.loaded_kernels() if rec.file in scope}
        self.assertTrue(scoped_types.issubset(set(coverage.COVERAGE_KERNEL_TYPES)))


if __name__ == "__main__":
    unittest.main()
