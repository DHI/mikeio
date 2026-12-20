from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, get_type_hints

import matplotlib as mpl
import pytest
from matplotlib.axes import Axes

import mikeio
from mikeio import Mesh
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
    Plotter,
)
from mikeio.spatial._FM_geometry import GeometryFMPlotter
from mikeio.spatial._FM_geometry_layered import GeometryFMVerticalProfilePlotter
from mikeio.spatial._grid_geometry import Grid2DPlotter

mpl.use("Agg")
mpl.rcParams.update({"figure.max_open_warning": 100})


def _geometry(path: str) -> Any:
    obj: Any = mikeio.open(path)
    return obj.geometry


PLOTTER_CLASSES: tuple[type[Any], ...] = (
    DataArrayPlotter,
    DataArrayPlotterGrid1D,
    DataArrayPlotterGrid2D,
    DataArrayPlotterFM,
    DataArrayPlotterFMVerticalColumn,
    DataArrayPlotterFMVerticalProfile,
    DataArrayPlotterPointSpectrum,
    DataArrayPlotterLineSpectrum,
    DataArrayPlotterAreaSpectrum,
    GeometryFMPlotter,
    Grid2DPlotter,
    GeometryFMVerticalProfilePlotter,
)


def _plot_methods(cls: type[Any]) -> list[tuple[str, Callable[..., Any]]]:
    methods: list[tuple[str, Callable[..., Any]]] = []
    for name, member in inspect.getmembers(cls, predicate=inspect.isfunction):
        if name == "__call__" or not name.startswith("_"):
            methods.append((name, member))
    return methods


@pytest.mark.parametrize("cls", PLOTTER_CLASSES, ids=lambda c: c.__name__)
def test_every_plot_method_follows_call_contract(cls: type[Any]) -> None:
    methods = _plot_methods(cls)
    assert methods
    for name, method in methods:
        sig = inspect.signature(method)
        params = list(sig.parameters.values())
        assert params[0].name == "self", f"{cls.__name__}.{name}"
        assert len(params) > 1, f"{cls.__name__}.{name}"
        ax = params[1]
        assert ax.name == "ax", f"{cls.__name__}.{name}: first argument is {ax.name}"
        assert ax.default is None, f"{cls.__name__}.{name}: ax default is {ax.default}"
        for p in params[2:]:
            assert p.kind in (
                inspect.Parameter.KEYWORD_ONLY,
                inspect.Parameter.VAR_KEYWORD,
            ), f"{cls.__name__}.{name}: {p.name} is {p.kind.name}"
        names = {p.name for p in params}
        assert "figsize" in names, f"{cls.__name__}.{name} has no figsize"
        assert "title" in names, f"{cls.__name__}.{name} has no title"
        assert any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params
        ), f"{cls.__name__}.{name} has no **kwargs"
        if "add_colorbar" in names:
            assert (
                "label" in names
            ), f"{cls.__name__}.{name} has add_colorbar but no label"
        assert get_type_hints(method).get("return") is Axes, f"{cls.__name__}.{name}"


def test_dataarray_plot_is_annotated_with_protocol() -> None:
    assert get_type_hints(mikeio.DataArray).get("plot") is Plotter


def test_point_spectrum_plot_methods_expose_shared_arguments() -> None:
    for name in ("__call__", "pcolormesh", "contour", "contourf"):
        method = getattr(DataArrayPlotterPointSpectrum, name)
        params = inspect.signature(method).parameters
        for expected in ("ax", "figsize", "title", "label", "add_colorbar"):
            assert expected in params, f"PointSpectrum.{name} missing {expected}"


def test_hist_returns_axes() -> None:
    da = mikeio.read("tests/testdata/gebco_sound.dfs2")[0]
    ax = da.plot.hist(bins=5, title="histogram")
    assert isinstance(ax, Axes)
    assert ax.get_title() == "histogram"


def test_arguments_after_ax_are_keyword_only() -> None:
    import matplotlib.pyplot as plt

    da = mikeio.read("tests/testdata/HD2D.dfsu", time=0)["Surface elevation"]
    geom = _geometry("tests/testdata/FakeLake.dfsu")
    _, ax = plt.subplots()
    with pytest.raises(TypeError):
        da.plot.contourf(ax, (4, 4))
    with pytest.raises(TypeError):
        geom.plot.mesh(ax, "Mesh")
    plt.close("all")


def test_title_is_applied_by_explicit_call_argument() -> None:
    import matplotlib.pyplot as plt

    da_fm = mikeio.read("tests/testdata/HD2D.dfsu", time=0)["Surface elevation"]
    assert da_fm.plot(title="My map").get_title() == "My map"
    da_grid = mikeio.read("tests/testdata/gebco_sound.dfs2")[0]
    assert da_grid.plot(title="My grid").get_title() == "My grid"
    da_spec = mikeio.read("tests/testdata/spectra/pt_spectra.dfsu")[0]
    assert da_spec.plot(title="My spectrum").get_title() == "My spectrum"
    plt.close("all")


def test_deprecated_plot_methods_removed() -> None:
    da_fm = mikeio.read("tests/testdata/HD2D.dfsu", time=0)["Surface elevation"]
    da_spec = mikeio.read("tests/testdata/spectra/pt_spectra.dfsu")[0]
    assert not hasattr(da_fm.plot, "patch")
    assert not hasattr(da_spec.plot, "patch")


def test_deprecated_plot_keywords_removed() -> None:
    da_fm = mikeio.read("tests/testdata/HD2D.dfsu", time=0)["Surface elevation"]
    geom = _geometry("tests/testdata/FakeLake.dfsu")
    msh = Mesh("tests/testdata/odense_rough.mesh")
    da_spec = mikeio.read("tests/testdata/spectra/pt_spectra.dfsu")[0]
    da_profile = mikeio.Dfsu2DV("tests/testdata/oresund_vertical_slice.dfsu").read(
        time=1, items=1
    )[0]

    with pytest.raises(TypeError):
        da_fm.plot(plot_type="contour")
    with pytest.raises(TypeError):
        geom.plot(plot_type="contour")
    with pytest.raises(TypeError):
        msh.plot(plot_type="patch")
    with pytest.raises(TypeError):
        da_spec.plot(plot_type="shaded")
    with pytest.raises(TypeError):
        geom.plot.contourf(levels=None, n_refinements=1)
    with pytest.raises(TypeError):
        da_fm.plot.contourf(n_refinements=1)
    with pytest.raises(TypeError):
        da_profile.plot(cmin=0, cmax=1)
    with pytest.raises(TypeError):
        da_spec.plot(rmin=0.05)
    with pytest.raises(TypeError):
        da_spec.plot(rmax=8)


GEOMETRIES: list[tuple[str, Callable[[], Any]]] = [
    (
        "dfs0",
        lambda: mikeio.read("tests/testdata/random.dfs0")[0],
    ),
    (
        "dfs1",
        lambda: mikeio.read("tests/testdata/tide1.dfs1")[0],
    ),
    (
        "dfs2",
        lambda: mikeio.read("tests/testdata/gebco_sound.dfs2")[0],
    ),
    (
        "fm2d",
        lambda: mikeio.read("tests/testdata/HD2D.dfsu", time=0)["Surface elevation"],
    ),
    (
        "vertical_column",
        lambda: mikeio.read("tests/testdata/oresund_sigma_z.dfsu").sel(
            x=333934.1, y=6158101.5
        )["Temperature"],
    ),
    (
        "vertical_profile",
        lambda: mikeio.read(
            "tests/testdata/oresund_vertical_slice.dfsu", time=1, items=1
        )[0],
    ),
    (
        "point_spectrum",
        lambda: mikeio.read("tests/testdata/spectra/pt_spectra.dfsu")[0],
    ),
    (
        "line_spectrum",
        lambda: mikeio.read("tests/testdata/spectra/line_spectra.dfsu")[0],
    ),
    (
        "area_spectrum",
        lambda: mikeio.read("tests/testdata/spectra/area_spectra.dfsu")[0],
    ),
    (
        "mesh",
        lambda: Mesh("tests/testdata/odense_rough.mesh"),
    ),
    (
        "fm_geometry",
        lambda: _geometry("tests/testdata/FakeLake.dfsu"),
    ),
    (
        "grid2d_geometry",
        lambda: _geometry("tests/testdata/gebco_sound.dfs2"),
    ),
    (
        "vertical_profile_geometry",
        lambda: _geometry("tests/testdata/oresund_vertical_slice.dfsu"),
    ),
]


@pytest.mark.parametrize("case", GEOMETRIES, ids=lambda case: case[0])
def test_plot_returns_axes(case: tuple[str, Callable[[], Any]]) -> None:
    import matplotlib.pyplot as plt

    _, make_plottable = case
    ax = make_plottable().plot()
    assert isinstance(ax, Axes)
    plt.close("all")
