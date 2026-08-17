"""kernels.manager NAIF tier - Unit test

@author: Matthew Maclay
"""

import datetime
import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import responses

from curryer import spicierpy, utils
from curryer.kernels import discovery, manager
from curryer.spicierpy import ext

logger = logging.getLogger(__name__)
utils.enable_logging(extra_loggers=[__name__])

NAIF_URL = discovery.NAIF_GENERIC_KERNELS_URL

LSK_NAME = "naif0012.tls"
DE_NAME = "de440s.bsp"
TPC_NAME = "pck00011.tpc"
FK_NAME = "earth_assoc_itrf93.tf"
PREDICT_NAME = "earth_2000_200628_2100_predict.bpc"
HIGH_PREC_NAME = "earth_000101_250607_250314.bpc"

TEXT_PCK_CONTENT = b"KPL/PCK\n\n\\begindata\nBODY399_TEST_VALUE = ( 1.0 )\n\\begintext\n"


def _index_page(*names):
    return "\n".join(f'<a href="{name}">{name}</a>' for name in names)


class ManagerNaifTierTestCase(unittest.TestCase):
    def setUp(self):
        self.__tmp_dir = tempfile.TemporaryDirectory(prefix="/tmp/")
        self.addCleanup(self.__tmp_dir.cleanup)
        self.tmp_dir = Path(self.__tmp_dir.name)
        self.cache_dir = self.tmp_dir / "cache"

        # Real furnishable payloads for every served kernel.
        repo_generic = Path(manager.__file__).parents[2] / "data" / "generic"
        payload_dir = self.tmp_dir / "payloads"
        payload_dir.mkdir()
        self.payloads = {
            LSK_NAME: (Path(manager.__file__).parent.parent / "data" / "generic" / LSK_NAME).read_bytes(),
            DE_NAME: self._write_spk(payload_dir / DE_NAME).read_bytes(),
            TPC_NAME: TEXT_PCK_CONTENT,
            FK_NAME: (repo_generic / FK_NAME).read_bytes(),
            PREDICT_NAME: self._write_bpc(payload_dir / PREDICT_NAME).read_bytes(),
            HIGH_PREC_NAME: self._write_bpc(payload_dir / HIGH_PREC_NAME).read_bytes(),
        }

    @staticmethod
    def _write_spk(filename, body=301, first=0.0, last=86400.0):
        handle = spicierpy.spkopn(str(filename), "test-spk", 0)
        states = [[0.0] * 6 for _ in range(2)]
        spicierpy.spkw08(handle, body, 399, "J2000", first, last, "testseg", 1, 2, states, first, last - first)
        spicierpy.spkcls(handle)
        return filename

    @staticmethod
    def _write_bpc(filename, classid=3000, first=0.0, last=86400.0):
        handle = spicierpy.pckopn(str(filename), "test-bpc", 0)
        cdata = [0.0] * 6
        spicierpy.pckw02(handle, classid, "J2000", first, last, "testseg", last - first, 1, 1, cdata, first)
        spicierpy.pckcls(handle)
        return filename

    def _register_naif_responses(self):
        responses.add(responses.GET, NAIF_URL + "lsk/", body=_index_page(LSK_NAME))
        responses.add(responses.GET, NAIF_URL + "spk/planets/", body=_index_page(DE_NAME))
        responses.add(responses.GET, NAIF_URL + "pck/", body=_index_page(TPC_NAME, PREDICT_NAME, HIGH_PREC_NAME))
        responses.add(responses.GET, NAIF_URL + "fk/planets/", body=_index_page(FK_NAME))
        for name, payload in self.payloads.items():
            subdir = discovery.NAIF_SUBDIR_BY_EXTENSION[name.rsplit(".", 1)[-1]]
            responses.add(responses.GET, NAIF_URL + subdir + name, body=payload)

    @staticmethod
    def _pool_files():
        return {rec.file for rec in ext.loaded_kernels()}

    @responses.activate
    def test_load_naif_kernels_both_furnish_order(self):
        self._register_naif_responses()
        with manager.KernelManager(cache_dir=self.cache_dir) as mgr:
            mgr.load_naif_kernels()

            names = [Path(fn).name for fn in mgr.loaded]
            self.assertEqual([LSK_NAME, DE_NAME, TPC_NAME, FK_NAME, PREDICT_NAME, HIGH_PREC_NAME], names)
            self.assertTrue(set(mgr.loaded).issubset(self._pool_files()))

        self.assertEqual([], mgr.loaded)

    @responses.activate
    def test_earth_orientation_selection_variants(self):
        self._register_naif_responses()
        expected = {
            "none": [LSK_NAME, DE_NAME, TPC_NAME],
            "predict": [LSK_NAME, DE_NAME, TPC_NAME, FK_NAME, PREDICT_NAME],
            "high_precision": [LSK_NAME, DE_NAME, TPC_NAME, FK_NAME, HIGH_PREC_NAME],
        }
        for selection, expected_names in expected.items():
            with self.subTest(earth_orientation=selection):
                with manager.KernelManager(earth_orientation=selection, cache_dir=self.cache_dir) as mgr:
                    mgr.load_naif_kernels()
                    self.assertEqual(expected_names, [Path(fn).name for fn in mgr.loaded])

    @responses.activate
    def test_local_generic_dir_short_circuits_network(self):
        # Nothing registered with responses: any network access errors out.
        local_dir = self.tmp_dir / "generic"
        local_dir.mkdir()
        for name, payload in self.payloads.items():
            (local_dir / name).write_bytes(payload)
        # A stale decoy: the most recent local version must win.
        (local_dir / "naif0011.tls").write_bytes(self.payloads[LSK_NAME])

        with manager.KernelManager(generic_kernel_dir=local_dir, cache_dir=self.cache_dir) as mgr:
            mgr.load_naif_kernels()
            names = [Path(fn).name for fn in mgr.loaded]
            self.assertEqual([LSK_NAME, DE_NAME, TPC_NAME, FK_NAME, PREDICT_NAME, HIGH_PREC_NAME], names)
            for fn in mgr.loaded:
                self.assertEqual(local_dir, Path(fn).parent)

    @responses.activate
    def test_rolling_kernels_use_cache_timeout(self):
        self._register_naif_responses()
        timeout = datetime.timedelta(hours=6)
        recorded = []
        payload_files = {name: self.tmp_dir / "fetched" / name for name in self.payloads}
        (self.tmp_dir / "fetched").mkdir()
        for name, payload in self.payloads.items():
            payload_files[name].write_bytes(payload)

        def fake_fetch(source, max_age=None, cache_dir=None):
            name = source.rsplit("/", 1)[-1]
            recorded.append((name, max_age))
            return payload_files[name]

        with patch("curryer.kernels.cache.fetch", side_effect=fake_fetch):
            with manager.KernelManager(cache_timeout=timeout, cache_dir=self.cache_dir) as mgr:
                mgr.load_naif_kernels()

        ages = dict(recorded)
        self.assertEqual(6, len(recorded))
        for static_name in (LSK_NAME, DE_NAME, TPC_NAME, FK_NAME):
            self.assertIsNone(ages[static_name], f"{static_name} should never go stale")
        for rolling_name in (PREDICT_NAME, HIGH_PREC_NAME):
            self.assertEqual(timeout, ages[rolling_name], f"{rolling_name} should use cache_timeout")

    @responses.activate
    def test_idempotent_reload(self):
        self._register_naif_responses()
        with manager.KernelManager(cache_dir=self.cache_dir) as mgr:
            mgr.load_naif_kernels()
            first = list(mgr.loaded)
            mgr.load_naif_kernels()
            self.assertEqual(first, mgr.loaded)

    @responses.activate
    def test_flat_test_mirror(self):
        mirror = "https://test.example.edu/kernels/"
        responses.add(responses.GET, mirror, body=_index_page(*self.payloads))
        for name, payload in self.payloads.items():
            responses.add(responses.GET, mirror + name, body=payload)

        with manager.KernelManager(naif_url=mirror, use_test_naif_url=True, cache_dir=self.cache_dir) as mgr:
            mgr.load_naif_kernels()
            self.assertEqual(6, len(mgr.loaded))

    @responses.activate
    def test_unload_resets_naif_state(self):
        self._register_naif_responses()
        mgr = manager.KernelManager(cache_dir=self.cache_dir)
        mgr.load_naif_kernels()
        mgr.unload()
        self.assertIsNone(mgr._naif_kernel_files)
        # A fresh cache dir forces re-resolution; entries are warm so no re-download.
        mgr.load_naif_kernels()
        self.assertEqual(6, len(mgr.loaded))
        mgr.unload()


if __name__ == "__main__":
    unittest.main()
