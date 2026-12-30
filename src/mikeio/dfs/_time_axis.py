"""The time axis of a dfs file: reading it, selecting on it and writing it."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from mikecore.DfsFactory import DfsFactory
from mikecore.DfsFile import TimeAxisType

from .._time import DateTimeSelector, _is_time_label
from ..eum import TimeStepUnit

# A relative time axis has no start date. dfs1-dfs3 and dfsu count from here;
# Dfs0 returns a TimedeltaIndex instead.
_RELATIVE_ORIGIN = datetime(1970, 1, 1)


@dataclass(frozen=True)
class _TimeAxis:
    """The time axis in a file header, copied out while the file is open.

    Every question about a file's time is answered here, so that the file
    classes know nothing of units, offsets or axis types. Only axes in seconds
    are supported, see adr/015-time-axes-in-seconds-only.md.

    A non-equidistant axis keeps its timestamps with the data, not in the
    header, so there only positions can be selected.
    """

    axis_type: TimeAxisType
    n_timesteps: int
    origin: datetime
    """What the times stored with the data are relative to."""
    offset: float
    """Seconds from origin to the first timestep."""
    header_step: float | None
    """Seconds between timesteps as written in the file, which can be 0. Equidistant axes only."""
    span: float | None
    """Seconds spanned by the axis. Non-equidistant axes only."""

    @staticmethod
    def from_mikecore(time_axis: Any) -> _TimeAxis:
        """Copy the values from a mikecore temporal axis of an open file.

        Raises
        ------
        ValueError
            If the time unit is not seconds

        """
        unit = time_axis.TimeUnit
        if unit != TimeStepUnit.SECOND:
            name = getattr(unit, "name", str(unit)).removeprefix("eumU")
            raise ValueError(
                f"The time axis of the file has the unit '{name}'. Only files with a time axis in seconds are supported."
            )

        axis_type = TimeAxisType(time_axis.TimeAxisType)
        is_equidistant = _is_equidistant(axis_type)
        return _TimeAxis(
            axis_type=axis_type,
            n_timesteps=time_axis.NumberOfTimeSteps,
            origin=(
                time_axis.StartDateTime if _is_calendar(axis_type) else _RELATIVE_ORIGIN
            ),
            offset=time_axis.StartTimeOffset,
            header_step=time_axis.TimeStep if is_equidistant else None,
            span=None if is_equidistant else time_axis.TimeSpan,
        )

    @property
    def is_equidistant(self) -> bool:
        return _is_equidistant(self.axis_type)

    @property
    def is_calendar(self) -> bool:
        """False for a relative axis, which has no start date."""
        return _is_calendar(self.axis_type)

    @property
    def start_time(self) -> datetime:
        return self.origin + timedelta(seconds=self.offset)

    @property
    def step(self) -> float | None:
        """Seconds between timesteps, None if non-equidistant.

        Some files with a single timestep have a step of 0, which is read as 1.
        """
        if self.header_step is None:
            return None
        return self.header_step if self.header_step > 0 else 1.0

    def index(self) -> pd.DatetimeIndex:
        """Timestamps of all timesteps, without reading data."""
        if self.step is None:
            raise NotImplementedError(
                "The timestamps of a non-equidistant file are stored with the data. "
                "Read the data to get them: read().time"
            )
        return pd.date_range(
            start=self.start_time,
            periods=self.n_timesteps,
            freq=pd.Timedelta(seconds=self.step),
        )

    def relative_time(self, step: int) -> float:
        """Time of a timestep as it is stored with the data, equidistant axes only."""
        assert self.header_step is not None
        return self.offset + step * self.header_step

    def to_datetime(self, relative_times: Any) -> pd.DatetimeIndex:
        """Timestamps from the times stored with the data."""
        return pd.to_datetime(relative_times, unit="s", origin=self.origin)

    def to_relative(self, time: pd.DatetimeIndex) -> NDArray[np.float64]:
        """Times to store with the data; an equidistant file ignores them."""
        if self.is_equidistant:
            return np.zeros(len(time))
        return np.asarray((time - self.origin).total_seconds(), dtype=np.float64)

    def select(
        self, time: int | Sequence[int] | str | datetime | slice | None
    ) -> tuple[bool, list[int]]:
        """Find the positions of the selected timesteps.

        Returns
        -------
        tuple[bool, list[int]]
            whether a single timestep was asked for, and the positions

        """
        if self.is_equidistant:
            self._check_step()
            index = self.index()
        elif _is_label(time):
            raise NotImplementedError(
                "Cannot select by timestamp in a non-equidistant file, its timestamps are stored with the data. "
                "Select after reading, read().sel(time=...), or select by position, e.g. time=0."
            )
        else:
            # only the length matters when selecting by position
            index = pd.DatetimeIndex(np.zeros(self.n_timesteps, dtype="M8[s]"))

        steps = DateTimeSelector(index).isel(time)
        single = isinstance(time, (int, datetime)) or (
            isinstance(time, str) and len(steps) == 1
        )
        return single, steps

    def _check_step(self) -> None:
        assert self.header_step is not None
        if self.header_step > 0:
            return
        if self.n_timesteps > 1:
            raise ValueError(
                f"Time step must be a positive number. Time step in the file is {self.header_step} seconds."
            )
        warnings.warn(
            f"Time step is {self.header_step} seconds. This must be a positive number. Setting to 1 second."
        )


def _create_calendar_axis(
    time: pd.DatetimeIndex, *, equidistant: bool, step: float
) -> Any:
    """Create the mikecore time axis for a new file.

    The header stores the start in whole seconds. A fraction goes in the start
    offset of an equidistant axis, and with the data in a non-equidistant file
    (see `_TimeAxis.to_relative`).
    """
    factory = DfsFactory()
    start = time[0].floor("s")
    if equidistant:
        offset = (time[0] - start).total_seconds()
        return factory.CreateTemporalEqCalendarAxis(
            TimeStepUnit.SECOND, start, offset, step
        )
    return factory.CreateTemporalNonEqCalendarAxis(TimeStepUnit.SECOND, start)


def _is_equidistant(axis_type: TimeAxisType) -> bool:
    return axis_type in (
        TimeAxisType.CalendarEquidistant,
        TimeAxisType.TimeEquidistant,
    )


def _is_calendar(axis_type: TimeAxisType) -> bool:
    return axis_type in (
        TimeAxisType.CalendarEquidistant,
        TimeAxisType.CalendarNonEquidistant,
    )


def _is_label(key: object) -> bool:
    """True for keys that select by timestamp, given as a string or a datetime."""
    if isinstance(key, slice):
        return _is_label(key.start) or _is_label(key.stop)
    if isinstance(key, (list, tuple)):
        return any(_is_label(k) for k in key)
    return isinstance(key, str) or _is_time_label(key)
