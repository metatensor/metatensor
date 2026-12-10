import os

import pytest

import metatensor as mts
from metatensor._c_api import mts_status_t
from metatensor._c_lib import _compatible_versions, parse_version


def test_cmake_prefix_path():
    assert os.path.exists(mts.utils.cmake_prefix_path)


def test_parse_version():
    assert parse_version("1.2.3") == (1, 2, 3)
    assert parse_version("0.4.0-dev42") == (0, 4, 0)

    message = "Invalid version string format"
    with pytest.raises(ValueError, match=message):
        parse_version("1.2")


def test_compatible_versions():
    assert _compatible_versions("1.3.4", "1.2.0")
    assert _compatible_versions("0.2.4", "0.2.0")

    # different major version
    assert not _compatible_versions("2.0.0", "1.2.0")
    # different minor version for 0.x
    assert not _compatible_versions("0.3.0", "0.2.0")


def test_enum():
    assert repr(mts_status_t) == "<Enum mts_status_t>"

    status = mts_status_t(mts_status_t.MTS_BUFFER_SIZE_ERROR)
    assert repr(status) == "mts_status_t.MTS_BUFFER_SIZE_ERROR"
    assert repr(mts_status_t(12345)) == "mts_status_t.12345"

    assert status == mts_status_t.MTS_BUFFER_SIZE_ERROR
    assert status == mts_status_t(mts_status_t.MTS_BUFFER_SIZE_ERROR)
    assert status != mts_status_t(mts_status_t.MTS_SUCCESS)
    assert status != "MTS_BUFFER_SIZE_ERROR"

    assert hash(status) == hash(mts_status_t.MTS_BUFFER_SIZE_ERROR)
