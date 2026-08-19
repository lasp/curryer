"""kernels.manager dynamic tier - Unit test

@author: Matthew Maclay
"""

import logging
import shutil
import tempfile
import unittest
from pathlib import Path

import responses

from curryer import spicierpy, utils
from curryer.kernels import manager
from curryer.spicierpy import ext

logger = logging.getLogger(__name__)
utils.enable_logging(extra_loggers=[__name__])

GENERIC_DIR = Path(manager.__file__).parents[2] / "data" / "generic"
LSK_NAME = "naif0012.tls"
TEXT_PCK_CONTENT = b"KPL/PCK\n\n\\begindata\nBODY399_TEST_VALUE = ( 1.0 )\n\\begintext\n"

REMOTE_URL = "https://mirror.example.edu/granules/remote_granule.bsp"


class _CloudPath:
    """Stand-in for a cloud path object: stringifies to a URI, not a `pathlib.Path`."""

    def __init__(self, uri):
        self._uri = uri

    def __str__(self):
        return self._uri


class ManagerDynamicTierTestCase(unittest.TestCase):
    def setUp(self):
        self.__tmp_dir = tempfile.TemporaryDirectory(prefix="/tmp/")
        self.addCleanup(self.__tmp_dir.cleanup)
        self.addCleanup(spicierpy.kclear)
        self.tmp_dir = Path(self.__tmp_dir.name)
        self.cache_dir = self.tmp_dir / "cache"

        # Local generic set so the base tiers never touch the network
        # (earth_orientation="none" needs only LSK + DE + text PCK).
        self.generic_dir = self.tmp_dir / "generic"
        self.generic_dir.mkdir()
        shutil.copy2(GENERIC_DIR / LSK_NAME, self.generic_dir)
        self._write_spk(self.generic_dir / "de440s.bsp", body=301)
        (self.generic_dir / "pck00011.tpc").write_bytes(TEXT_PCK_CONTENT)

        # One granule's drop: two kernels plus files the expansion must skip.
        self.granule_dir = self.tmp_dir / "granule"
        self.granule_dir.mkdir()
        self.spk_a = self._write_spk(self.granule_dir / "a_granule.bsp", body=-999201)
        self.spk_b = self._write_spk(self.granule_dir / "b_granule.bsp", body=-999202)
        (self.granule_dir / "manifest.txt").write_text("not a kernel\n")
        (self.granule_dir / "nested").mkdir()
        self._write_spk(self.granule_dir / "nested" / "c_granule.bsp", body=-999203)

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
        return manager.KernelManager(**kwargs)

    @staticmethod
    def _pool_files():
        return [rec.file for rec in ext.loaded_kernels()]

    def _pool_spks_under(self, directory):
        """Furnished SPK paths under `directory`, in pool (load) order."""
        directory = str(directory)
        return [rec.file for rec in ext.loaded_kernels(ext.KernelType.SPK) if rec.file.startswith(directory)]

    def test_ordered_sources_furnish_in_order(self):
        mgr = self._manager()
        self.addCleanup(mgr.unload)
        mgr.load_dynamic_kernels([self.spk_b, self.spk_a])

        self.assertEqual([str(self.spk_b), str(self.spk_a)], self._pool_spks_under(self.granule_dir))
        # The base tiers furnished underneath, so the LSK is in place too.
        self.assertIn(str(self.generic_dir / LSK_NAME), self._pool_files())

    def test_directory_form_is_sorted_and_filtered(self):
        mgr = self._manager()
        self.addCleanup(mgr.unload)
        mgr.load_dynamic_kernels(self.granule_dir)

        # Sorted by name, no manifest.txt, and not recursive.
        self.assertEqual([str(self.spk_a), str(self.spk_b)], self._pool_spks_under(self.granule_dir))

    def test_local_sources_furnish_in_place(self):
        mgr = self._manager()
        self.addCleanup(mgr.unload)
        mgr.load_dynamic_kernels([self.spk_a])

        self.assertIn(str(self.spk_a), self._pool_files())
        self.assertFalse((self.cache_dir / self.spk_a.name).exists(), "Local granule kernels must not be copied")

    @responses.activate
    def test_remote_source_resolves_through_cache(self):
        responses.add(responses.GET, REMOTE_URL, body=self.spk_a.read_bytes())
        mgr = self._manager()
        self.addCleanup(mgr.unload)
        mgr.load_dynamic_kernels([REMOTE_URL])

        cached = self.cache_dir / "remote_granule.bsp"
        self.assertTrue(cached.is_file())
        self.assertIn(str(cached), self._pool_files())

    @responses.activate
    def test_a_lone_cloud_path_is_one_source_not_a_sequence(self):
        responses.add(responses.GET, REMOTE_URL, body=self.spk_a.read_bytes())
        mgr = self._manager()
        self.addCleanup(mgr.unload)
        mgr.load_dynamic_kernels(_CloudPath(REMOTE_URL))

        self.assertIn(str(self.cache_dir / "remote_granule.bsp"), self._pool_files())

    def test_repeat_load_is_a_noop(self):
        mgr = self._manager()
        self.addCleanup(mgr.unload)
        mgr.load_dynamic_kernels([self.spk_a, self.spk_b])
        before = self._pool_files()

        mgr.load_dynamic_kernels([self.spk_a, self.spk_b])
        self.assertEqual(before, self._pool_files())

    def test_partial_overlap_loads_only_the_new_kernel(self):
        mgr = self._manager()
        self.addCleanup(mgr.unload)
        mgr.load_dynamic_kernels([self.spk_a])
        mgr.load_dynamic_kernels([self.spk_a, self.spk_b])

        self.assertEqual([str(self.spk_a), str(self.spk_b)], self._pool_spks_under(self.granule_dir))

    def test_unload_dynamic_keeps_base_tiers(self):
        mgr = self._manager()
        self.addCleanup(mgr.unload)
        mgr.load_dynamic_kernels([self.spk_a, self.spk_b])
        mgr.unload_dynamic()

        self.assertEqual([], self._pool_spks_under(self.granule_dir))
        self.assertIn(str(self.generic_dir / LSK_NAME), self._pool_files())

        # The next granule loads onto the same base tiers.
        mgr.load_dynamic_kernels([self.spk_b])
        self.assertEqual([str(self.spk_b)], self._pool_spks_under(self.granule_dir))

    def test_unload_dynamic_without_a_load_is_harmless(self):
        mgr = self._manager()
        mgr.unload_dynamic()
        self.assertEqual([], mgr.loaded)

    def test_unload_resets_dynamic_state(self):
        mgr = self._manager()
        mgr.load_dynamic_kernels([self.spk_a])
        mgr.unload()

        self.assertIsNone(mgr._dynamic_kernel_files)
        self.assertEqual([], self._pool_files())

    def test_standalone_dynamic_load_skips_base_tiers(self):
        mgr = self._manager()
        self.addCleanup(mgr.unload)
        mgr.load_dynamic_kernels([self.spk_a], load_base_tiers=False)

        self.assertEqual([str(self.spk_a)], self._pool_files())

    def test_directory_inside_a_sequence_raises(self):
        mgr = self._manager()
        self.addCleanup(mgr.unload)
        with self.assertRaises(ValueError) as context:
            mgr.load_dynamic_kernels([self.spk_a, self.granule_dir])
        self.assertIn("not directories", str(context.exception))

    def test_empty_sequence_raises(self):
        mgr = self._manager()
        self.addCleanup(mgr.unload)
        with self.assertRaises(ValueError) as context:
            mgr.load_dynamic_kernels([])
        self.assertIn("No dynamic kernel sources", str(context.exception))

    def test_directory_without_kernels_raises(self):
        empty_dir = self.tmp_dir / "empty_granule"
        empty_dir.mkdir()
        (empty_dir / "manifest.txt").write_text("no kernels here\n")

        mgr = self._manager()
        self.addCleanup(mgr.unload)
        with self.assertRaises(FileNotFoundError) as context:
            mgr.load_dynamic_kernels(empty_dir)
        self.assertIn("No kernel files", str(context.exception))


if __name__ == "__main__":
    unittest.main()
