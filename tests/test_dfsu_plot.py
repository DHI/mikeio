from typing import Any

import numpy as np
import pytest
import matplotlib as mpl

from mikeio import Mesh
import mikeio

mpl.use("Agg")
mpl.rcParams.update({"figure.max_open_warning": 100})


##################################################
# these tests will not run if matplotlib is not installed
##################################################
pytest.importorskip("matplotlib")


@pytest.fixture
def hd2d_dfs() -> None:
    return mikeio.open("tests/testdata/HD2D.dfsu")


def test_plot_dfsu_contour_mixedmesh() -> None:
    dfs = mikeio.open("tests/testdata/FakeLake.dfsu")
    geometry = dfs.geometry
    geometry.plot.contour(levels=5)
    geometry.plot.contourf(
        title="contourf",
        show_mesh=False,
        levels=[-30, -24, -22, -10, -8],
    )
    assert True


def test_plot_dfsu_n_refinements() -> None:
    dfs = mikeio.open("tests/testdata/FakeLake.dfsu")
    geometry = dfs.geometry
    with pytest.warns(FutureWarning, match="n_refinements"):
        geometry.plot.contourf(levels=None, n_refinements=1)


def test_plot_dfsu_contourf_fills_the_domain() -> None:
    """Node values beyond the range of the Element values are filled too."""
    from matplotlib.tri import TriContourSet

    da = mikeio.read("tests/testdata/HD2D.dfsu", items="U velocity", time=-1)[0]

    ax = da.plot.contourf()

    (filled,) = [c for c in ax.collections if isinstance(c, TriContourSet)]
    rings = [r for path in filled.get_paths() for r in path.to_polygons()]
    # shoelace area of each closed ring; holes run clockwise, so they subtract
    area = sum(0.5 * (r[:-1, 0] * r[1:, 1] - r[1:, 0] * r[:-1, 1]).sum() for r in rings)
    assert area == pytest.approx(da.geometry.get_element_area().sum(), rel=1e-6)


def test_plot_dfsu_vmin_vmax_zero_is_respected() -> None:
    import matplotlib.pyplot as plt

    # surface elevation spans -0.76 to 1.17, so 0 differs from both data limits
    da = mikeio.read("tests/testdata/HD2D.dfsu", time=0)["Surface elevation"]
    ax = da.plot.contourf(vmin=0, vmax=1)
    assert ax.collections[-1].norm.vmin == 0
    ax = da.plot.pcolormesh(vmin=-0.5, vmax=0)
    assert ax.collections[-1].norm.vmax == 0
    plt.close("all")


def test_plot_dfsu_contour_subset_not_allowed(hd2d_dfs):
    dfs = hd2d_dfs
    da = dfs.read(items="Surface elevation", time=0)[0]
    elem40 = np.arange(40)
    with pytest.raises(Exception):
        da.plot.contour(elements=elem40)


def test_plot_mesh() -> None:
    msh = Mesh("tests/testdata/odense_rough.mesh")
    msh.plot(show_mesh=False)
    assert True


def test_plot_mesh_outline() -> None:
    msh = Mesh("tests/testdata/odense_rough.mesh")
    msh.plot.outline()


@pytest.mark.parametrize(
    "plot_type, method",
    [("patch", "pcolormesh"), ("contourf", "contourf"), ("outline_only", "outline")],
)
def test_plot_type_is_deprecated(plot_type: str, method: str) -> None:
    msh = Mesh("tests/testdata/odense_rough.mesh")
    with pytest.warns(FutureWarning, match=rf"\.plot\.{method}\(\)"):
        msh.plot(plot_type=plot_type)
    da = mikeio.read("tests/testdata/HD2D.dfsu", time=0)["Surface elevation"]
    with pytest.warns(FutureWarning, match="plot_type"):
        da.plot(plot_type=plot_type)


def test_plot_mesh_ax() -> None:
    import matplotlib.pyplot as plt

    msh = Mesh("tests/testdata/odense_rough.mesh")
    _, ax = plt.subplots()
    msh.plot(ax=ax)
    assert True


def test_plot_mesh_boundary_nodes() -> None:
    msh = Mesh("tests/testdata/odense_rough.mesh")
    msh.plot.boundary_nodes()
    msh.plot.boundary_nodes(["Land", "Sea"])
    assert True


def test_plot_invalid() -> None:
    msh = Mesh("tests/testdata/odense_rough.mesh")
    with pytest.warns(FutureWarning), pytest.raises(Exception):
        msh.plot(plot_type="invalid")


def test_plot_dfsu_vertical_profile() -> None:
    import matplotlib.pyplot as plt

    dfs = mikeio.Dfsu2DV("tests/testdata/oresund_vertical_slice.dfsu")

    da = dfs.read(time=1, items=1)[0]

    # defaults
    da.plot()
    da.plot(
        title="txt",
        label="txt",
        edge_color="0.3",
        vmin=0,
        vmax=20,
        cmap="plasma",
        figsize=(2, 2),
    )
    _, ax = plt.subplots()
    da.plot(ax=ax)
    assert True

    plt.close("all")


def test_da_plot() -> None:
    import matplotlib.pyplot as plt

    ds = mikeio.read("tests/testdata/FakeLake.dfsu")
    da = ds[0]
    da.plot()
    da.plot(show_mesh=True)
    da.plot.contour()
    da.plot.contourf(show_mesh=True, cmap="terrain", levels=[-30, -20, -10, 0])
    da.plot.outline()

    dam = da.max()
    dam.plot.contour()
    dam.plot.contourf()
    dam.plot.outline()

    da.max("space").plot()

    plt.close("all")


def test_geometry_fm_plot() -> None:
    dfs = mikeio.open("tests/testdata/FakeLake.dfsu")
    g = dfs.geometry
    g.plot()
    g.plot.outline()
    g.plot.mesh()
    g.plot.contour()
    g.plot.contourf()


def test_plot_non_utm_file() -> None:
    ds = mikeio.read("tests/testdata/FakeLake_NONUTM.dfsu")
    da = ds[0]
    da.plot()


def test_plot_timeseries() -> None:
    ds = mikeio.read("tests/testdata/HD2D.dfsu")

    # just make sure it runs
    ds["Surface elevation"].isel(element=0).plot.line()
    ds["Surface elevation"].isel(time=-1).plot.line()


def test_plot_vertical_transect() -> None:
    ds = mikeio.read("tests/testdata/oresund_sigma_z.dfsu")

    dsp = ds.sel(x=333934.1, y=6158101.5)
    da = dsp["Temperature"]
    da.plot.pcolormesh()


def test_plot_point_spectrum() -> None:
    # directional spectra
    da = mikeio.read("tests/testdata/spectra/line_dir_spectra.dfsu")[0]
    da.isel(node=4).plot()

    # frequency spectra
    da2 = mikeio.read("tests/testdata/spectra/line_freq_spectra.dfsu")[0]
    da2_pt = da2.isel(node=4)
    da2_pt.plot()

    # 2d spectra
    da_pt = mikeio.read("tests/testdata/spectra/pt_spectra.dfsu")[0]
    da_pt.plot.pcolormesh()
    with pytest.warns(FutureWarning, match="pcolormesh"):
        da_pt.plot.patch()
    da_pt.plot.contour()
    da_pt.plot.contourf()


def test_layered_plot_warning_points_at_caller() -> None:
    da = mikeio.read("tests/testdata/oresund_sigma_z.dfsu", time=0)["Temperature"]
    with pytest.warns(FutureWarning, match="surface layer") as record:
        da.plot()
    assert record[0].filename == __file__


def _vertical_column() -> mikeio.DataArray:
    ds = mikeio.read("tests/testdata/oresund_sigma_z.dfsu")
    return ds.sel(x=333934.1, y=6158101.5)["Temperature"]


def test_timeseries_dates_formatted_on_the_figure_of_ax() -> None:
    import matplotlib.pyplot as plt

    _, ax = plt.subplots()
    plt.figure()  # the current figure is not the one holding ax
    mikeio.read("tests/testdata/HD2D.dfsu")[0].isel(element=0).plot(ax=ax)
    assert ax.get_xticklabels()[0].get_rotation() == 30
    plt.close("all")


def test_vertical_column_legend_goes_to_ax() -> None:
    import matplotlib.pyplot as plt

    _, ax = plt.subplots()
    _, other_ax = plt.subplots()  # current axes
    _vertical_column().plot(ax=ax)
    assert ax.get_legend() is not None
    assert other_ax.get_legend() is None
    plt.close("all")


def test_spectrum_hm0_is_computed_only_when_plotting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mikeio.dataset._data_plot as data_plot

    def fail(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Hm0 computed")

    monkeypatch.setattr(data_plot, "_calc_Hm0", fail)
    da = mikeio.read("tests/testdata/spectra/line_spectra.dfsu")[0]
    da.isel(time=0)
    with pytest.raises(AssertionError, match="Hm0 computed"):
        da.plot()


def test_2d_spectrum_plots_on_given_polar_ax() -> None:
    import matplotlib.pyplot as plt

    da = mikeio.read("tests/testdata/spectra/pt_spectra.dfsu")[0]
    _, ax = plt.subplots(subplot_kw={"projection": "polar"})
    assert da.plot(ax=ax) is ax
    assert da.plot.contour(ax=ax, add_colorbar=False) is ax
    assert len(plt.get_fignums()) == 1
    plt.close("all")


def test_2d_spectrum_rejects_non_polar_ax() -> None:
    import matplotlib.pyplot as plt

    da = mikeio.read("tests/testdata/spectra/pt_spectra.dfsu")[0]
    _, ax = plt.subplots()
    with pytest.raises(ValueError, match="polar"):
        da.plot(ax=ax)
    plt.close("all")
