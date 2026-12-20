from __future__ import annotations

import inspect
import sys
from collections.abc import Callable, Iterator
from typing import Any, cast, get_type_hints

import matplotlib as mpl
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.colors import Colormap, to_rgba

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
)
from mikeio.dataset._data_plot import Plotter
from mikeio.spatial._FM_geometry import GeometryFMPlotter
from mikeio.spatial._FM_geometry_layered import GeometryFMVerticalProfilePlotter
from mikeio.spatial._grid_geometry import Grid2DPlotter

mpl.use("Agg")
mpl.rcParams.update({"figure.max_open_warning": 100})


@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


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
        globalns = {**vars(sys.modules[method.__module__]), "Axes": Axes}
        globalns["Colormap"] = Colormap
        assert (
            get_type_hints(method, globalns=globalns).get("return") is Axes
        ), f"{cls.__name__}.{name}"


def test_dataarray_plot_is_annotated_with_protocol() -> None:
    assert get_type_hints(mikeio.DataArray).get("plot") is Plotter


def test_plotter_protocol_is_internal() -> None:
    import mikeio.dataset

    assert "Plotter" not in mikeio.dataset.__all__
    assert not hasattr(mikeio.dataset, "Plotter")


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


def test_dataset_plot_figsize_is_keyword_only() -> None:
    ds = mikeio.read("tests/testdata/random.dfs0")
    ax = ds.plot(figsize=(4, 3))
    assert isinstance(ax, Axes)
    with pytest.raises(TypeError):
        ds.plot((4, 3))  # type: ignore[misc]


def test_fm_plot_kwargs_reach_matplotlib() -> None:
    da = mikeio.read("tests/testdata/HD2D.dfsu", time=0)["Surface elevation"]
    assert da.plot(alpha=0.5).collections[0].get_alpha() == 0.5
    assert da.plot.pcolormesh(alpha=0.5).collections[0].get_alpha() == 0.5
    assert da.plot.contourf(alpha=0.5, levels=5).collections[0].get_alpha() == 0.5
    assert da.plot.contour(alpha=0.5, levels=5).collections[0].get_alpha() == 0.5
    edges = np.asarray(
        cast(Any, da.plot(edgecolors="red").collections[0].get_edgecolor()),
        dtype=float,
    )
    np.testing.assert_allclose(edges, [to_rgba("red")])


def test_mesh_kwargs_override_defaults() -> None:
    import matplotlib.pyplot as plt

    msh = Mesh("tests/testdata/odense_rough.mesh")
    cases: tuple[dict[str, Any], ...] = (
        {"edgecolor": "red", "facecolor": "blue", "linewidths": 0.5},
        {"edgecolors": "red", "facecolors": "blue", "linewidth": 0.5},
    )
    for kwargs in cases:
        ax = msh.plot.mesh(**kwargs)
        patch_collection = ax.collections[0]
        edgecolor = np.asarray(cast(Any, patch_collection.get_edgecolor()), dtype=float)
        facecolor = np.asarray(cast(Any, patch_collection.get_facecolor()), dtype=float)
        linewidth = np.asarray(cast(Any, patch_collection.get_linewidth()), dtype=float)
        np.testing.assert_allclose(edgecolor, [to_rgba("red")])
        np.testing.assert_allclose(facecolor, [to_rgba("blue")])
        assert linewidth[0] == 0.5
        plt.close("all")


def test_mesh_and_outline_titles_are_consistent() -> None:
    da_fm = mikeio.read("tests/testdata/HD2D.dfsu", time=0)["Surface elevation"]
    geom = _geometry("tests/testdata/FakeLake.dfsu")
    assert da_fm.plot.mesh().get_title() == "Mesh"
    assert geom.plot.mesh().get_title() == "Mesh"
    assert da_fm.plot.mesh(title=None).get_title() == ""
    assert geom.plot.mesh(title=None).get_title() == ""
    assert da_fm.plot.outline().get_title() == "Outline"
    assert geom.plot.outline().get_title() == "Outline"
    assert da_fm.plot.outline(title=None).get_title() == ""
    assert geom.plot.outline(title=None).get_title() == ""


def test_vertical_profile_edgecolor_is_preserved() -> None:
    da = mikeio.Dfsu2DV("tests/testdata/oresund_vertical_slice.dfsu").read(
        time=1, items=1
    )[0]
    ax = da.plot(edgecolor="red")
    edges = np.asarray(cast(Any, ax.collections[0].get_edgecolor()), dtype=float)
    np.testing.assert_allclose(edges, [to_rgba("red")])
    ax = da.plot(edge_color="blue")
    edges = np.asarray(cast(Any, ax.collections[0].get_edgecolor()), dtype=float)
    np.testing.assert_allclose(edges, [to_rgba("blue")])


@pytest.mark.parametrize(
    "make_plot",
    [
        pytest.param(
            lambda ax: mikeio.read("tests/testdata/tide1.dfs1")[0].plot.pcolormesh(
                ax=ax
            ),
            id="grid1d_pcolormesh",
        ),
        pytest.param(
            lambda ax: mikeio.read("tests/testdata/gebco_sound.dfs2")[0].plot.contourf(
                ax=ax
            ),
            id="grid2d_contourf",
        ),
        pytest.param(
            lambda ax: mikeio.read("tests/testdata/gebco_sound.dfs2")[
                0
            ].plot.pcolormesh(ax=ax),
            id="grid2d_pcolormesh",
        ),
        pytest.param(
            lambda ax: mikeio.read("tests/testdata/oresund_sigma_z.dfsu")
            .sel(x=333934.1, y=6158101.5)["Temperature"]
            .plot.pcolormesh(ax=ax),
            id="vertical_column_pcolormesh",
        ),
    ],
)
def test_grid_plot_colorbar_uses_given_axes(make_plot: Callable[[Axes], Axes]) -> None:
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2)
    fig.canvas.draw()
    before = ax2.get_position().bounds
    plt.sca(ax2)
    ax = make_plot(ax1)
    fig.canvas.draw()
    assert ax is ax1
    # autofmt_xdate adjusts heights; a colorbar on the wrong axes steals width
    after = ax2.get_position().bounds
    np.testing.assert_allclose([after[0], after[2]], [before[0], before[2]])


def test_grid_plot_uses_figure_of_given_axes() -> None:
    import matplotlib.pyplot as plt

    da = mikeio.read("tests/testdata/gebco_sound.dfs2")[0]
    fig1, ax1 = plt.subplots()
    fig2, ax2 = plt.subplots()
    plt.sca(ax2)
    ax = da.plot.pcolormesh(ax=ax1)
    assert ax is ax1
    assert len(fig1.axes) == 2
    assert len(fig2.axes) == 1


def test_spectrum_plot_uses_given_axes_for_colorbar() -> None:
    import matplotlib.pyplot as plt

    da = mikeio.read("tests/testdata/spectra/pt_spectra.dfsu")[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, subplot_kw={"projection": "polar"})
    fig.canvas.draw()
    before = ax2.get_position().bounds
    plt.sca(ax2)
    ax = da.plot.contour(ax=ax1)
    fig.canvas.draw()
    assert ax is ax1
    np.testing.assert_allclose(ax2.get_position().bounds, before)
    assert len(fig.axes) == 3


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

    with pytest.raises(TypeError, match="plot_type"):
        da_fm.plot(plot_type="contour")
    with pytest.raises(TypeError, match="plot_type"):
        geom.plot(plot_type="contour")
    with pytest.raises(TypeError, match="plot_type"):
        msh.plot(plot_type="patch")
    with pytest.raises(TypeError, match="plot_type"):
        da_spec.plot(plot_type="shaded")
    with pytest.raises(TypeError, match="n_refinements"):
        geom.plot.contourf(levels=None, n_refinements=1)
    with pytest.raises(TypeError, match="n_refinements"):
        da_fm.plot.contourf(n_refinements=1)
    with pytest.raises(TypeError, match="cmin"):
        da_profile.plot(cmin=0, cmax=1)
    with pytest.raises(TypeError, match="rmin"):
        da_spec.plot(rmin=0.05)
    with pytest.raises(TypeError, match="rmax"):
        da_spec.plot(rmax=8)


GEOMETRIES: list[tuple[str, Callable[[], Any]]] = [
    (
        "dfs0",
        lambda: mikeio.read("tests/testdata/random.dfs0")[0],
    ),
    (
        "generic_2d",
        lambda: mikeio.DataArray(np.arange(12.0).reshape(3, 4)),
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
