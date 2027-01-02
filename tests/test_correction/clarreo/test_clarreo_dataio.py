"""CLARREO-specific data I/O tests against a mocked S3 bucket."""

from __future__ import annotations

import datetime as dt

import boto3
import pytest
from moto import mock_aws

from curryer.correction.dataio import S3Configuration, find_netcdf_objects

L0_KEY = "L0/telemetry/hps_navigation/20170115/CPF_TLM_L0.V00-000.hps_navigation-20170115-0.0.0.nc"
L1A_KEYS = [
    "L1a/nadir/20220603/nadir-20220603T235111-step21-geolocation_creation-0.0.0.nc",
    "L1a/nadir/20220603/nadir-20220603T235952-step22-geolocation_creation-0.0.0.nc",
]


@pytest.fixture
def clarreo_bucket(monkeypatch):
    """Create a mocked bucket with the layout of the CLARREO one, including files that must not be found."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    with mock_aws():
        client = boto3.client("s3")
        client.create_bucket(Bucket="clarreo")
        for key in (
            L0_KEY,
            L0_KEY.replace("20170115", "20170116"),
            L0_KEY.replace(".nc", ".txt"),
            *L1A_KEYS,
            L1A_KEYS[0].replace("20220603", "20220604"),
        ):
            client.put_object(Bucket="clarreo", Key=key, Body=b"")
        yield


@pytest.mark.usefixtures("clarreo_bucket")
def test_clarreo_find_l0_objects():
    """Find L0 telemetry objects of one day with the default S3 client."""
    config = S3Configuration("clarreo", "L0/telemetry/hps_navigation/")
    keys = find_netcdf_objects(config, start_date=dt.date(2017, 1, 15), end_date=dt.date(2017, 1, 15))
    assert keys == [L0_KEY]


@pytest.mark.usefixtures("clarreo_bucket")
def test_clarreo_find_l1a_objects():
    """Find L1a science objects of one day with the default S3 client."""
    config = S3Configuration("clarreo", "L1a/nadir/")
    keys = find_netcdf_objects(config, start_date=dt.date(2022, 6, 3), end_date=dt.date(2022, 6, 3))
    assert keys == L1A_KEYS
