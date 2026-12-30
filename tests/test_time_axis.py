"""The time axis of a dfs file, on its own and through each file format."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from mikecore.DfsFile import TimeAxisType
from mikecore.DfsFileFactory import DfsFileFactory

import mikeio
from mikeio.dfs import _TimeAxis
from mikeio.eum import TimeStepUnit

EQUIDISTANT = _TimeAxis(
    axis_type=TimeAxisType.CalendarEquidistant,
    n_timesteps=4,
    origin=datetime(2000, 1, 1),
    offset=0.0,
    header_step=1.5,
    span=None,
)
NON_EQUIDISTANT = _TimeAxis(
    axis_type=TimeAxisType.CalendarNonEquidistant,
    n_timesteps=3,
    origin=datetime(2000, 1, 1),
    offset=0.0,
    header_step=None,
    span=4 * 86400.0,
)

UNEVEN = pd.DatetimeIndex(["2000-01-01", "2000-01-02", "2000-01-05"])
SUBSECOND = pd.date_range("2017-10-27T12:34:00.250", periods=3, freq="500ms")
SUBSECOND_UNEVEN = pd.DatetimeIndex(
    ["2000-01-01T00:00:00.250", "2000-01-01T00:00:01", "2000-01-01T00:00:03.500"]
)

FORMATS = ["dfs0", "dfs1", "dfs2", "dfs3", "dfsu", "dfsu3d"]
HEADER_TIME_ONLY = ["dfs1", "dfs2", "dfs3", "dfsu", "dfsu3d"]


def make_dataset(fmt: str, time: pd.DatetimeIndex) -> mikeio.Dataset:
    if fmt in ("dfsu", "dfsu3d"):
        name = "HD2D.dfsu" if fmt == "dfsu" else "basin_3d.dfsu"
        ds = mikeio.read(f"tests/testdata/{name}", items=0, time=0)
        n = len(time)
        zn_first: Any = ds[0]._zn
        zn = None if fmt == "dfsu" else np.stack([zn_first] * n)
        data = np.stack([ds[0].to_numpy()] * n)
        return mikeio.Dataset(
            [
                mikeio.DataArray(
                    data,
                    time=time,
                    geometry=ds.geometry,
                    zn=zn,
                    item=mikeio.ItemInfo("A"),
                )
            ]
        )
    geometry: Any = {
        "dfs0": None,
        "dfs1": mikeio.Grid1D(nx=3, dx=1.0),
        "dfs2": mikeio.Grid2D(nx=3, ny=2, dx=1.0),
        "dfs3": mikeio.Grid3D(nx=3, ny=2, nz=2, dx=1.0, dy=1.0, dz=1.0),
    }[fmt]
    shape = {"dfs0": (), "dfs1": (3,), "dfs2": (2, 3), "dfs3": (2, 2, 3)}[fmt]
    data = np.ones((len(time), *shape), dtype=np.float32)
    return mikeio.Dataset(
        [
            mikeio.DataArray(
                data, time=time, geometry=geometry, item=mikeio.ItemInfo("A")
            )
        ]
    )


def write(tmp_path: Path, fmt: str, time: pd.DatetimeIndex) -> Path:
    fp = tmp_path / f"a.{fmt[:4]}"
    make_dataset(fmt, time).to_dfs(fp)
    return fp


def open_file(fp: Path) -> Any:
    return mikeio.open(fp)


def times(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    return list(index)


# The axis on its own


@pytest.mark.parametrize("unit", list(TimeStepUnit))
def test_only_seconds_are_supported(unit: TimeStepUnit) -> None:
    axis = SimpleNamespace(
        TimeUnit=unit,
        TimeAxisType=TimeAxisType.CalendarEquidistant,
        NumberOfTimeSteps=2,
        StartDateTime=datetime(2000, 1, 1),
        StartTimeOffset=0.0,
        TimeStep=1.0,
    )
    if unit == TimeStepUnit.SECOND:
        assert _TimeAxis.from_mikecore(axis).step == 1.0
    else:
        with pytest.raises(ValueError, match="in seconds"):
            _TimeAxis.from_mikecore(axis)


def test_index_keeps_fractional_steps_and_offset() -> None:
    axis = replace(EQUIDISTANT, offset=3600.0)
    expected = pd.date_range("2000-01-01 01:00", periods=4, freq="1500ms")
    assert times(axis.index()) == times(expected)
    assert axis.start_time == expected[0]


def test_non_equidistant_axis_has_no_index() -> None:
    with pytest.raises(NotImplementedError, match="Read the data"):
        NON_EQUIDISTANT.index()


@pytest.mark.parametrize(
    "time,expected",
    [
        (None, (False, [0, 1, 2])),
        (0, (True, [0])),
        (-1, (True, [2])),
        ([0, -1], (False, [0, 2])),
        (slice(1, None), (False, [1, 2])),
    ],
)
def test_select_by_position_in_non_equidistant_axis(
    time: Any, expected: tuple[bool, list[int]]
) -> None:
    assert NON_EQUIDISTANT.select(time) == expected


@pytest.mark.parametrize(
    "time",
    [
        "2000-01-02",
        datetime(2000, 1, 2),
        slice("2000-01-02", None),
        ["2000-01-01", "2000-01-02"],
        UNEVEN,
    ],
)
def test_select_by_timestamp_in_non_equidistant_axis_is_refused(time: Any) -> None:
    with pytest.raises(NotImplementedError, match=r"read\(\)\.sel"):
        NON_EQUIDISTANT.select(time)


def test_select_by_timestamp_in_equidistant_axis() -> None:
    axis = replace(EQUIDISTANT, header_step=86400.0)
    assert axis.select("2000-01-02") == (True, [1])
    assert axis.select(slice("2000-01-02", "2000-01-03")) == (False, [1, 2])
    assert axis.select(datetime(2000, 1, 4)) == (True, [3])


# Through the file formats


def test_file_not_in_seconds_is_refused() -> None:
    fp = "tests/testdata/neq_daily_time_unit.dfs0"
    with pytest.raises(ValueError, match="'day'.*seconds"):
        mikeio.open(fp)
    with pytest.raises(ValueError, match="'day'.*seconds"):
        mikeio.read(fp)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("step", ["1500ms", "500ms", "12h"])
def test_open_and_read_agree_on_time(tmp_path: Path, fmt: str, step: str) -> None:
    time = pd.date_range("2000-01-01", periods=4, freq=step)
    fp = write(tmp_path, fmt, time)

    dfs = open_file(fp)
    assert times(dfs.time) == times(time)
    assert times(dfs.read().time) == times(time)
    assert dfs.start_time == time[0]
    assert dfs.end_time == time[-1]
    repr(dfs)


@pytest.mark.parametrize("fmt", FORMATS)
def test_subsecond_start_is_kept(tmp_path: Path, fmt: str) -> None:
    dfs = open_file(write(tmp_path, fmt, SUBSECOND))

    assert times(dfs.read().time) == times(SUBSECOND)
    assert times(dfs.time) == times(SUBSECOND)
    assert dfs.start_time == SUBSECOND[0]
    assert dfs.end_time == SUBSECOND[-1]


@pytest.mark.parametrize("time", [UNEVEN, SUBSECOND_UNEVEN], ids=["days", "subsecond"])
@pytest.mark.parametrize("fmt", FORMATS)
def test_non_equidistant_times_are_kept(
    tmp_path: Path, fmt: str, time: pd.DatetimeIndex
) -> None:
    dfs = open_file(write(tmp_path, fmt, time))

    assert times(dfs.read().time) == times(time)
    assert dfs.end_time == time[-1]


@pytest.mark.parametrize("fmt", HEADER_TIME_ONLY)
def test_non_equidistant_file_selects_by_position_only(
    tmp_path: Path, fmt: str
) -> None:
    dfs = open_file(write(tmp_path, fmt, UNEVEN))
    repr(dfs)

    assert times(dfs.read(time=[0, -1]).time) == [UNEVEN[0], UNEVEN[2]]
    with pytest.raises(NotImplementedError, match="Read the data"):
        dfs.time
    with pytest.raises(NotImplementedError, match=r"read\(\)\.sel"):
        dfs.read(time="2000-01-02")


def test_non_equidistant_dfs0_still_selects_by_timestamp(tmp_path: Path) -> None:
    dfs = open_file(write(tmp_path, "dfs0", UNEVEN))

    assert times(dfs.time) == times(UNEVEN)
    assert times(dfs.read(time="2000-01-02").time) == [UNEVEN[1]]


@pytest.mark.parametrize("fmt", ["dfs2", "dfs3", "dfsu", "dfsu3d"])
def test_append_updates_time(tmp_path: Path, fmt: str) -> None:
    time = pd.date_range("2000-01-01", periods=4, freq="D")
    dfs = open_file(write(tmp_path, fmt, time[:2]))
    assert dfs.end_time == time[1]

    dfs.append(make_dataset(fmt, time[2:]))

    assert dfs.n_timesteps == 4
    assert times(dfs.time) == times(time)
    assert dfs.end_time == time[-1]


@pytest.mark.parametrize("fmt", ["dfs2", "dfs3", "dfsu", "dfsu3d"])
def test_append_to_non_equidistant_file_keeps_times(tmp_path: Path, fmt: str) -> None:
    more = pd.DatetimeIndex(["2000-01-07", "2000-01-08", "2000-01-20"])
    dfs = open_file(write(tmp_path, fmt, UNEVEN))

    dfs.append(make_dataset(fmt, more))

    assert times(dfs.read().time) == times(UNEVEN) + times(more)


def test_start_offset_shifts_file_time(tmp_path: Path) -> None:
    time = pd.date_range("2000-01-01", periods=3, freq="h")
    fp = write(tmp_path, "dfs2", time)
    dfs = DfsFileFactory.DfsGenericOpenEdit(str(fp))
    dfs.FileInfo.TimeAxis.StartTimeOffset = 1800.0
    dfs.Close()

    opened = open_file(fp)
    assert times(opened.time) == times(time + pd.Timedelta("30min"))
    assert times(opened.read().time) == times(opened.time)


def test_extract_track_from_file_with_subsecond_start(tmp_path: Path) -> None:
    ds = mikeio.read("tests/testdata/HD2D.dfsu", items=2)
    values = ds[0].to_numpy()
    time = pd.date_range("2000-01-01T00:00:00.500", periods=ds.n_timesteps, freq="s")
    fp = tmp_path / "a.dfsu"
    mikeio.Dataset(
        [
            mikeio.DataArray(
                values, time=time, geometry=ds.geometry, item=mikeio.ItemInfo("A")
            )
        ]
    ).to_dfs(fp)
    x, y = ds.geometry.element_coordinates[100, :2]
    track = pd.DataFrame({"x": x, "y": y}, index=time[:-1] + pd.Timedelta("750ms"))

    result = open_file(fp).extract_track(track, method="nearest")

    expected = 0.25 * values[:-1, 100] + 0.75 * values[1:, 100]
    np.testing.assert_allclose(result[2].to_numpy(), expected, rtol=1e-4)
