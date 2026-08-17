"""kernels.manager static tier - Unit test

@author: Matthew Maclay
"""

import logging
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import responses

from curryer import spicierpy, utils
from curryer.kernels import create, manager
from curryer.spicierpy import ext

logger = logging.getLogger(__name__)
utils.enable_logging(extra_loggers=[__name__])

REPO_DIR = Path(manager.__file__).parents[2]
CLARREO_DIR = REPO_DIR / "data" / "clarreo"
SPK_CONFIG = CLARREO_DIR / "cprs_base_v01.fixed_offset.spk.json"

TEXT_PCK_CONTENT = b"KPL/PCK\n\n\\begindata\nBODY399_TEST_VALUE = ( 1.0 )\n\\begintext\n"


class ManagerStaticTierTestCase(unittest.TestCase):
    def setUp(self):
        self.__tmp_dir = tempfile.TemporaryDirectory(prefix="/tmp/")
        self.addCleanup(self.__tmp_dir.cleanup)
        self.tmp_dir = Path(self.__tmp_dir.name)
        self.cache_dir = self.tmp_dir / "cache"

        # Local generic-kernel dir so the NAIF tier never touches the network
        # (earth_orientation="none" needs only LSK + DE + text PCK).
        self.generic_dir = self.tmp_dir / "generic"
        self.generic_dir.mkdir()
        shutil.copy2(Path(manager.__file__).parent.parent / "data" / "generic" / "naif0012.tls", self.generic_dir)
        self._write_spk(self.generic_dir / "de440s.bsp")
        (self.generic_dir / "pck00011.tpc").write_bytes(TEXT_PCK_CONTENT)

        # Body name/ID definitions the CPRS configs rely on — in production
        # these come from the metakernel's `mappings` (see cprs_v01.kernels
        # .tm.json); frames come from the config's frame_kernel.
        spicierpy.boddef("ISS_SC", -125544)
        spicierpy.boddef("CPRS_BASE", -125544208)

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
        return manager.KernelManager(**kwargs)

    @responses.activate
    def test_build_and_furnish_clarreo_fixture(self):
        with self._manager() as mgr:
            mgr.load_static_kernels()

            generated = [fn for fn in mgr.loaded if fn.endswith(".bsp") and "cprs_base_v01" in fn]
            self.assertEqual(1, len(generated), f"Expected one generated kernel in: {mgr.loaded}")
            generated_path = Path(generated[0])
            self.assertEqual(self.cache_dir, generated_path.parent, "Generated kernel should land in the cache")
            self.assertTrue(generated_path.is_file())
            self.assertIn(generated[0], {rec.file for rec in ext.loaded_kernels()})

            # The NAIF tier loads first as part of the contract.
            self.assertIsNotNone(mgr._naif_kernel_files)

        self.assertFalse(str(generated_path) in {rec.file for rec in ext.loaded_kernels()})

    @responses.activate
    def test_cache_hit_skips_rebuild(self):
        with self._manager() as mgr:
            mgr.load_static_kernels()

        # A second manager with the same config must reuse the cached binary:
        # any KernelCreator invocation here is a failure.
        with patch.object(create.KernelCreator, "write_from_json", side_effect=AssertionError("rebuilt")):
            with self._manager() as mgr:
                mgr.load_static_kernels()
                self.assertTrue(any("cprs_base_v01" in fn for fn in mgr.loaded))

    @responses.activate
    def test_config_edit_triggers_rebuild(self):
        # The config references its frame kernel relative to itself, so the
        # copy needs the sibling FK too.
        edited_config = self.tmp_dir / SPK_CONFIG.name
        shutil.copy2(SPK_CONFIG, edited_config)
        shutil.copy2(CLARREO_DIR / "cprs_v01.frames.fk.tf", self.tmp_dir)

        with self._manager(static_config_paths=[edited_config]) as mgr:
            mgr.load_static_kernels()
            first = next(fn for fn in mgr.loaded if fn.endswith(".bsp") and "cprs_base_v01" in fn)

        # Any content change (here: a position tweak) must produce a new entry.
        edited_config.write_text(edited_config.read_text().replace("6.797", "6.798"))
        with self._manager(static_config_paths=[edited_config]) as mgr:
            mgr.load_static_kernels()
            second = next(fn for fn in mgr.loaded if fn.endswith(".bsp") and "cprs_base_v01" in fn)

        self.assertNotEqual(first, second, "Edited config content must map to a different cache entry")

    @responses.activate
    def test_no_leapsecond_env_var_reliance(self):
        # The LSK must reach the build through the explicit override: the env
        # var is absent and default-file resolution is a hard failure.
        with patch.dict(os.environ):
            os.environ.pop("LEAPSECOND_FILE_ENV", None)
            with patch(
                "curryer.spicetime.leapsecond.find_default_file",
                side_effect=AssertionError("fell back to default LSK resolution"),
            ):
                with self._manager() as mgr:
                    mgr.load_static_kernels()
                    self.assertTrue(any("cprs_base_v01" in fn for fn in mgr.loaded))
        self.assertNotIn("LEAPSECOND_FILE_ENV", os.environ)

    @responses.activate
    def test_metakernel_kernels_furnished(self):
        # One directory serves both roles (NAIF-tier local lookup and the
        # metakernel's sds_dir): link the repo's generic kernels in beside
        # the synthetic NAIF set.
        for fn in (REPO_DIR / "data" / "generic").iterdir():
            if fn.is_file() and not (self.generic_dir / fn.name).exists():
                (self.generic_dir / fn.name).symlink_to(fn)

        with self._manager(
            static_config_paths=[],
            metakernel_path=CLARREO_DIR / "cprs_v01.kernels.tm.json",
            mission_dir=CLARREO_DIR,
        ) as mgr:
            mgr.load_static_kernels()
            names = {Path(fn).name for fn in mgr.loaded}
            self.assertIn("cprs_v01.frames.fk.tf", names)
            self.assertIn("de430_earth_sun_moon_20150101_20300101.bsp", names)

    @responses.activate
    def test_idempotent_reload(self):
        with self._manager() as mgr:
            mgr.load_static_kernels()
            first = list(mgr.loaded)
            mgr.load_static_kernels()
            self.assertEqual(first, mgr.loaded)


if __name__ == "__main__":
    unittest.main()
