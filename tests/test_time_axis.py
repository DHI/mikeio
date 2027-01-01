"""The time axis of a dfs file, on its own and through each file format."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from mikecore.DfsFile import DfsEqCalendarAxis, TimeAxisType
from mikecore.DfsFileFactory import DfsFileFactory
from mikecore.eum import eumUnit

import mikeio
from mikeio.dfs import _TimeAxis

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

UNITS = {
    eumUnit.eumUmillisec: 0.001,
    eumUnit.eumUminute: 60.0,
    eumUnit.eumUhour: 3600.0,
    eumUnit.eumUday: 86400.0,
}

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


def set_time_unit(fp: Path, unit: eumUnit) -> None:
    """Change the unit in the header only, so 2 seconds become e.g. 2 hours."""
    dfs = DfsFileFactory.DfsGenericOpenEdit(str(fp))
    dfs.FileInfo.TimeAxis.TimeUnit = unit
    dfs.Close()


def open_file(fp: Path) -> Any:
    return mikeio.open(fp)


def times(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    return list(index)


# The axis on its own


@pytest.mark.parametrize("unit,seconds", UNITS.items())
def test_header_is_converted_to_seconds(unit: eumUnit, seconds: float) -> None:
    header = DfsEqCalendarAxis(unit, datetime(2000, 1, 1), 3.0, 2.0, 4, 0)
    axis = _TimeAxis.from_mikecore(header)

    assert axis.step == pytest.approx(2 * seconds)
    assert axis.start_time == datetime(2000, 1, 1) + timedelta(seconds=3 * seconds)
    assert axis.stored_time(2) == pytest.approx(7.0)
    assert times(axis.to_datetime(np.array([3.0, 5.0, 7.0, 9.0]))) == times(
        axis.index()
    )


@pytest.mark.parametrize("unit", [eumUnit.eumUmonth, eumUnit.eumUyear])
def test_units_without_fixed_length_are_refused(unit: eumUnit) -> None:
    header = DfsEqCalendarAxis(unit, datetime(2000, 1, 1), 0.0, 1.0, 4, 0)
    with pytest.raises(ValueError, match="mikecore"):
        _TimeAxis.from_mikecore(header)


def test_times_in_days_are_not_off_by_a_rounding_error() -> None:
    expected = pd.date_range("2000-01-01", periods=5000, freq="20min")
    axis = replace(NON_EQUIDISTANT, n_timesteps=5000, seconds_per_unit=86400.0)
    assert times(axis.to_datetime(axis.to_relative(expected))) == times(expected)


def test_index_keeps_fractional_steps_and_offset() -> None:
    axis = replace(EQUIDISTANT, offset=3600.0)
    expected = pd.date_range("2000-01-01 01:00", periods=4, freq="1500ms")
    assert times(axis.index()) == times(expected)
    assert axis.start_time == expected[0]


@pytest.mark.parametrize("unit,seconds", [(eumUnit.eumUsec, 1.0), *UNITS.items()])
@pytest.mark.parametrize("n_timesteps", [1, 2, 4])
def test_index_has_freq(unit: eumUnit, seconds: float, n_timesteps: int) -> None:
    header = DfsEqCalendarAxis(unit, datetime(2000, 1, 1), 0.0, 2.0, n_timesteps, 0)
    index = _TimeAxis.from_mikecore(header).index()
    assert index.freq == pd.Timedelta(seconds=2 * seconds)


def test_index_has_freq_when_the_step_is_inexact_in_the_unit_of_the_file() -> None:
    header = DfsEqCalendarAxis(
        eumUnit.eumUday, datetime(2000, 1, 1), 0.0, 1 / 144, 1000, 0
    )
    assert _TimeAxis.from_mikecore(header).index().freq == pd.Timedelta("10min")


def test_index_has_no_freq_when_the_step_is_not_whole_nanoseconds() -> None:
    assert replace(EQUIDISTANT, n_timesteps=50, header_step=1 / 3).index().freq is None


@pytest.mark.parametrize("fmt", FORMATS)
def test_time_of_open_file_has_freq(tmp_path: Path, fmt: str) -> None:
    time = pd.date_range("2000-01-01", periods=4, freq="1500ms")
    dfs = open_file(write(tmp_path, fmt, time))
    assert dfs.time.freq == time.freq
    assert times(dfs.time.shift(1)) == times(time.shift(1))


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


def test_read_dfs0_in_days() -> None:
    dfs: Any = mikeio.open("tests/testdata/neq_daily_time_unit.dfs0")
    time = dfs.read().time

    assert times(time[:3] - time[0]) == [
        pd.Timedelta(0),
        pd.Timedelta("857 days 00:45:00"),
        pd.Timedelta("924 days 00:11:00"),
    ]
    assert times(dfs.time) == times(time)
    assert dfs.end_time == time[-1]


def test_read_dfs2_in_hours() -> None:
    dfs: Any = mikeio.open("tests/testdata/random.dfs2")
    time = dfs.read().time

    assert dfs.timestep == 12 * 3600
    assert time[1] - time[0] == pd.Timedelta("12h")
    assert times(dfs.time) == times(time)


@pytest.mark.parametrize("unit,seconds", UNITS.items())
@pytest.mark.parametrize("fmt", FORMATS)
def test_equidistant_file_in_other_unit(
    tmp_path: Path, fmt: str, unit: eumUnit, seconds: float
) -> None:
    fp = write(tmp_path, fmt, pd.date_range("2000-01-01", periods=4, freq="2s"))
    set_time_unit(fp, unit)
    expected = pd.date_range(
        "2000-01-01", periods=4, freq=pd.Timedelta(seconds=2 * seconds)
    )

    dfs = open_file(fp)
    assert dfs.timestep == pytest.approx(2 * seconds)
    assert times(dfs.time) == times(expected)
    assert times(dfs.read().time) == times(expected)
    assert dfs.end_time == expected[-1]
    assert times(dfs.read(time=slice(expected[1], expected[2])).time) == times(
        expected[1:3]
    )


@pytest.mark.parametrize("unit,seconds", UNITS.items())
@pytest.mark.parametrize("fmt", FORMATS)
def test_non_equidistant_file_in_other_unit(
    tmp_path: Path, fmt: str, unit: eumUnit, seconds: float
) -> None:
    start = pd.Timestamp("2000-01-01")
    fp = write(tmp_path, fmt, start + pd.to_timedelta([0, 1, 4], unit="s"))
    set_time_unit(fp, unit)
    expected = start + pd.to_timedelta(np.array([0, 1, 4]) * seconds, unit="s")

    dfs = open_file(fp)
    assert times(dfs.read().time) == times(expected)
    assert dfs.end_time == expected[-1]


@pytest.mark.parametrize("fmt", ["dfs2", "dfs3", "dfsu", "dfsu3d"])
def test_append_keeps_the_unit_of_the_file(tmp_path: Path, fmt: str) -> None:
    start = pd.Timestamp("2000-01-01")
    fp = write(tmp_path, fmt, start + pd.to_timedelta([0, 1, 4], unit="s"))
    set_time_unit(fp, eumUnit.eumUday)

    dfs = open_file(fp)
    dfs.append(make_dataset(fmt, start + pd.to_timedelta([6, 7, 19], unit="D")))

    expected = start + pd.to_timedelta([0, 1, 4, 6, 7, 19], unit="D")
    assert times(dfs.read().time) == times(expected)
    raw = DfsFileFactory.DfsGenericOpen(str(fp))
    assert raw.FileInfo.TimeAxis.TimeUnit == eumUnit.eumUday
    assert raw.ReadItemTimeStep(1, 5).Time == 19.0
    raw.Close()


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


@pytest.mark.parametrize("unit", [eumUnit.eumUsec, *UNITS])
@pytest.mark.parametrize("fmt", HEADER_TIME_ONLY)
def test_open_and_read_agree_on_steps_with_a_repeating_decimal(
    tmp_path: Path, fmt: str, unit: eumUnit
) -> None:
    fp = write(tmp_path, fmt, pd.date_range("2000-01-01", periods=50, freq="s"))
    dfs = DfsFileFactory.DfsGenericOpenEdit(str(fp))
    dfs.FileInfo.TimeAxis.TimeUnit = unit
    dfs.FileInfo.TimeAxis.TimeStep = 1 / 3
    dfs.Close()

    opened = open_file(fp)
    time = opened.read().time
    assert times(opened.time) == times(time)
    assert times(opened.read(time=time[-1]).time) == [time[-1]]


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


def test_extract_track_from_file_in_hours(tmp_path: Path) -> None:
    ds = mikeio.read("tests/testdata/HD2D.dfsu", items=2)
    values = ds[0].to_numpy()
    ds.time = pd.date_range("2000-01-01", periods=ds.n_timesteps, freq="s")
    fp = tmp_path / "a.dfsu"
    ds.to_dfs(fp)
    set_time_unit(fp, eumUnit.eumUhour)
    time = pd.date_range("2000-01-01", periods=ds.n_timesteps, freq="h")
    x, y = ds.geometry.element_coordinates[100, :2]
    track = pd.DataFrame({"x": x, "y": y}, index=time[:-1] + pd.Timedelta("45min"))

    result = open_file(fp).extract_track(track, method="nearest")

    expected = 0.25 * values[:-1, 100] + 0.75 * values[1:, 100]
    np.testing.assert_allclose(result[2].to_numpy(), expected, rtol=1e-4)
