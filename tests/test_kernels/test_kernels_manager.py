"""kernels.manager - Unit test

@author: Matthew Maclay
"""

import datetime
import logging
import tempfile
import unittest
from pathlib import Path

import responses

from curryer import spicierpy, utils
from curryer.kernels import manager
from curryer.spicierpy import ext

logger = logging.getLogger(__name__)
utils.enable_logging(extra_loggers=[__name__])

BODY_TEST = -999101


class ManagerSkeletonTestCase(unittest.TestCase):
    def setUp(self):
        self.__tmp_dir = tempfile.TemporaryDirectory(prefix="/tmp/")
        self.addCleanup(self.__tmp_dir.cleanup)
        self.tmp_dir = Path(self.__tmp_dir.name)

        self.spk_a = self._write_spk("a.bsp", BODY_TEST, 0.0, 1000.0)
        self.spk_b = self._write_spk("b.bsp", BODY_TEST - 1, 0.0, 1000.0)

    def _write_spk(self, basename, body, first, last):
        """Write a minimal type-8 SPK with one segment for `body` over ET [first, last]."""
        filename = self.tmp_dir / basename
        handle = spicierpy.spkopn(str(filename), "test-spk", 0)
        n, degree = 2, 1
        states = [[0.0] * 6 for _ in range(n)]
        spicierpy.spkw08(handle, body, 399, "J2000", first, last, "testseg", degree, n, states, first, last - first)
        spicierpy.spkcls(handle)
        return filename

    @staticmethod
    def _pool_files():
        return {rec.file for rec in ext.loaded_kernels()}

    def test_construct_defaults(self):
        mgr = manager.KernelManager()
        self.assertEqual([], mgr.loaded)
        self.assertEqual("both", mgr.earth_orientation)
        self.assertEqual((), mgr.static_config_paths)
        self.assertEqual(datetime.timedelta(days=1), mgr.cache_timeout)
        self.assertFalse(mgr.clear_pool_on_teardown)

    def test_constructor_params_are_plain_values(self):
        # The serializability contract: nothing live is created at construction.
        mgr = manager.KernelManager(
            generic_kernel_dir=self.tmp_dir,
            naif_url="https://mirror.example.edu/naif/",
            static_config_paths=[self.tmp_dir / "cfg.json"],
            metakernel_path=self.tmp_dir / "meta.tm.json",
            mission_dir=self.tmp_dir,
            earth_orientation="predict",
            use_test_naif_url=True,
            cache_timeout=None,
        )
        self.assertIsNone(mgr._loaded_kernels)
        self.assertEqual((self.tmp_dir / "cfg.json",), mgr.static_config_paths)

    def test_invalid_earth_orientation_raises(self):
        with self.assertRaises(ValueError) as context:
            manager.KernelManager(earth_orientation="high")
        self.assertIn("earth_orientation", str(context.exception))

    def test_furnish_tracks_loaded(self):
        mgr = manager.KernelManager()
        try:
            mgr.furnish(self.spk_a)
            self.assertEqual([str(self.spk_a)], mgr.loaded)
            self.assertIn(str(self.spk_a), self._pool_files())

            mgr.furnish([self.spk_b])
            self.assertEqual([str(self.spk_a), str(self.spk_b)], mgr.loaded)
        finally:
            mgr.unload()
        self.assertEqual([], mgr.loaded)
        self.assertNotIn(str(self.spk_a), self._pool_files())

    def test_targeted_teardown_leaves_other_kernels(self):
        with ext.load_kernel(self.spk_b):
            mgr = manager.KernelManager()
            mgr.furnish(self.spk_a)
            mgr.unload()

            pool = self._pool_files()
            self.assertNotIn(str(self.spk_a), pool, "Targeted teardown should unload the manager's kernel")
            self.assertIn(str(self.spk_b), pool, "Targeted teardown must not touch other users' kernels")

    def test_opt_in_clear_pool_teardown(self):
        kern = ext.load_kernel(self.spk_b)
        try:
            mgr = manager.KernelManager(clear_pool_on_teardown=True)
            mgr.furnish(self.spk_a)
            mgr.unload()

            self.assertEqual(set(), self._pool_files(), "Opt-in teardown should clear the whole pool")
        finally:
            # The pool is already cleared; drop the handle's tracking so its
            # cleanup does not try to unload the already-cleared kernel.
            kern._loaded.clear()

    def test_context_manager_unloads(self):
        with manager.KernelManager() as mgr:
            mgr.furnish(self.spk_a)
            self.assertIn(str(self.spk_a), self._pool_files())
        self.assertNotIn(str(self.spk_a), self._pool_files())
        self.assertEqual([], mgr.loaded)

    def test_text_kernel_unload_caveat(self):
        # Unloading a text kernel makes SPICE clear the pool and re-furnish
        # the remaining text kernels: directly set pool variables are lost.
        lsk = Path(manager.__file__).parent.parent / "data" / "generic" / "naif0012.tls"
        self.assertTrue(lsk.is_file())

        with manager.KernelManager() as mgr:
            mgr.furnish(lsk)
            spicierpy.pdpool("TEST_MANAGER_CAVEAT_VAR", [1.0])
            self.assertTrue(spicierpy.expool("TEST_MANAGER_CAVEAT_VAR"))
        self.assertFalse(
            spicierpy.expool("TEST_MANAGER_CAVEAT_VAR"),
            "Text-kernel unload clears directly set kernel-pool variables",
        )

    @responses.activate
    def test_tier_stubs_raise(self):
        # responses is active with nothing registered: a stub that turns real
        # must fail here loudly instead of silently reaching the network.
        mgr = manager.KernelManager()
        with self.assertRaises(NotImplementedError):
            mgr.load_static_kernels()
        with self.assertRaises(NotImplementedError):
            mgr.load_dynamic_kernels([])
        with self.assertRaises(NotImplementedError):
            mgr.ensure_furnished()


if __name__ == "__main__":
    unittest.main()
