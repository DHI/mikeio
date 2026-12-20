"""The typing-only Plotter Protocol behind DataArray.plot (ADR-012)."""

from __future__ import annotations

import inspect
from typing import Any, assert_type

import matplotlib as mpl
import pytest

import mikeio
from mikeio.dataset import (
    DataArrayPlotter,
    DataArrayPlotterAreaSpectrum,
    DataArrayPlotterFM,
    DataArrayPlotterFMVerticalColumn,
    DataArrayPlotterFMVerticalProfile,
    DataArrayPlotterGrid1D,
    DataArrayPlotterGrid2D,
    DataArrayPlotterLineSpectrum,
    DataArrayPlotterPointSpectrum,
)
from mikeio.dataset._data_plot import Plotter

mpl.use("Agg")

PLOTTERS: tuple[type[Any], ...] = (
    DataArrayPlotter,
    DataArrayPlotterGrid1D,
    DataArrayPlotterGrid2D,
    DataArrayPlotterFM,
    DataArrayPlotterFMVerticalColumn,
    DataArrayPlotterFMVerticalProfile,
    DataArrayPlotterPointSpectrum,
    DataArrayPlotterLineSpectrum,
    DataArrayPlotterAreaSpectrum,
)


@pytest.mark.parametrize("cls", PLOTTERS, ids=lambda c: c.__name__)
def test_every_plotter_takes_ax_then_figsize(cls: type[Any]) -> None:
    """da.plot(...) is called the same way whichever geometry da has."""
    params = list(inspect.signature(cls.__call__).parameters.values())
    assert [p.name for p in params[:3]] == ["self", "ax", "figsize"]
    assert params[1].default is None
    assert params[2].default is None
    assert params[-1].kind is inspect.Parameter.VAR_KEYWORD


def test_dataarray_plot_is_typed_as_plotter() -> None:
    da = mikeio.DataArray([0.0, 1.0])
    assert_type(da.plot, Plotter)


def test_protocol_is_not_public() -> None:
    assert "Plotter" not in mikeio.dataset.__all__
    assert not hasattr(mikeio, "Plotter")
