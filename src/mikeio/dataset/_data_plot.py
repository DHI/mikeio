from __future__ import annotations
import warnings
from typing import Any, Literal, Protocol, TYPE_CHECKING, Sequence

from matplotlib.colors import Colormap
from matplotlib.figure import Figure
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from ..spatial._FM_plot import _plot_map, _plot_vertical_profile

from .._spectral import plot_2dspectrum, calc_Hm0_from_spectrum
from ..eum import EUMType, ItemInfo
from ..spatial import GeometryUndefined, Grid1D, GeometryFM2D

if TYPE_CHECKING:
    from ..dataset import DataArray, Dataset


class Plotter(Protocol):
    """Common call interface of every DataArray plotter.

    Geometry-specific plotting methods are reached through ``__getattr__`` so
    they remain dynamically typed.
    """

    def __call__(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        label: str | None = None,
        **kwargs: Any,
    ) -> Axes: ...

    def __getattr__(self, name: str) -> Any: ...


class DataArrayPlotter:
    """Context aware plotter (sensible plotting according to geometry)."""

    def __init__(self, da: DataArray) -> None:
        self.da = da

    def __call__(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        """Plot DataArray according to geometry.

        Parameters
        ----------
        ax: matplotlib.axes, optional
            Adding to existing axis, instead of creating new fig
        figsize: (float, float), optional
            specify size of figure
        title: str, optional
            axes title
        **kwargs: Any
            additional arguments passed to the plotting function

        Returns
        -------
        <matplotlib.axes>

        """
        fig, ax = self._get_fig_ax(ax, figsize)

        if self.da.ndim == 1:
            if "time" in self.da.dims:
                return self._timeseries(self.da.values, fig, ax, title=title, **kwargs)
            else:
                return self._line_not_timeseries(
                    self.da.values, ax, title=title, **kwargs
                )

        if self.da.ndim == 2:
            if title is not None:
                ax.set_title(title)
            return ax.imshow(self.da.values, **kwargs)  # type: ignore

        # if everything else fails, plot histogram
        if title is not None:
            ax.set_title(title)
        return self._hist(ax, **kwargs)

    @staticmethod
    def _get_ax(
        ax: Axes | None = None, figsize: tuple[float, float] | None = None
    ) -> Axes:
        if ax is None:
            _, ax = plt.subplots(figsize=figsize)
        return ax

    @staticmethod
    def _get_fig_ax(
        ax: Axes | None = None, figsize: tuple[float, float] | None = None
    ) -> tuple[Figure, Axes]:
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = plt.gcf()
        return fig, ax

    def hist(
        self,
        ax: Axes | None = None,
        *,
        bins: int | str | Sequence[float] | None = None,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        """Plot DataArray as histogram (using ax.hist).

        Parameters
        ----------
        bins : int or sequence or str,
            If bins is an integer, it defines the number
            of equal-width bins in the range.
            If bins is a sequence, it defines the bin edges,
            including the left edge of the first bin and the
            right edge of the last bin.
            by default: rcParams["hist.bins"] (default: 10)
        ax: matplotlib.axes, optional
            Adding to existing axis, instead of creating new fig
        figsize: (float, float), optional
            specify size of figure
        title: str, optional
            axes title
        **kwargs: Any
            additional arguments passed to the plotting function

        See Also
        --------
        matplotlib.pyplot.hist

        Returns
        -------
        <matplotlib.axes>

        """
        ax = self._get_ax(ax, figsize)
        if title is not None:
            ax.set_title(title)
        return self._hist(ax, bins=bins, **kwargs)

    def _hist(
        self,
        ax: Axes,
        bins: int | str | Sequence[float] | None = None,
        **kwargs: Any,
    ) -> Axes:
        if bins is not None:
            kwargs["bins"] = bins
        ax.hist(self.da.values.ravel(), **kwargs)
        ax.set_xlabel(self._label_txt())
        return ax

    def line(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        """Plot data as lines (timeseries if time is present)."""
        fig, ax = self._get_fig_ax(ax, figsize)
        if "time" in self.da.dims:
            return self._timeseries(self.da.values, fig, ax, title=title, **kwargs)
        else:
            return self._line_not_timeseries(self.da.values, ax, title=title, **kwargs)

    def _timeseries(
        self,
        values: np.ndarray,
        fig: Figure,
        ax: Axes,
        title: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        if title is not None:
            ax.set_title(title)
        ax.plot(self.da.time, values, **kwargs)
        ax.set_xlabel("time")
        fig.autofmt_xdate()
        ax.set_ylabel(self._label_txt())
        return ax

    def _line_not_timeseries(
        self,
        values: np.ndarray,
        ax: Axes,
        title: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        if title is None:
            title = f"{self.da.time[0]}"
        ax.set_title(title)
        ax.plot(values, **kwargs)
        ax.set_xlabel(self.da.dims[0])
        ax.set_ylabel(self._label_txt())
        return ax

    def _label_txt(self) -> str:
        return f"{self.da.name} [{self.da.unit.short_name}]"


class DataArrayPlotterGrid1D(DataArrayPlotter):
    """Plot a DataArray with a Grid1D geometry.

    Examples
    --------
    ```{python}
    import mikeio
    da = mikeio.read("../data/tide1.dfs1")["Level"]
    da.plot()
    ```
    ```{python}
    da.plot.timeseries()
    ```


    """

    def __call__(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        _, ax = self._get_fig_ax(ax, figsize)
        if self.da.n_timesteps == 1:
            return self.line(ax, title=title, **kwargs)
        else:
            return self.pcolormesh(ax, title=title, **kwargs)

    def line(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        """Plot as spatial lines."""
        _, ax = self._get_fig_ax(ax, figsize)
        return self._lines(ax, title=title, **kwargs)

    def timeseries(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        """Plot as timeseries."""
        if self.da.n_timesteps == 1:
            raise ValueError("Not possible with single timestep DataArray")
        fig, ax = self._get_fig_ax(ax, figsize)
        return super()._timeseries(self.da.values, fig, ax, title=title, **kwargs)

    def imshow(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        label: str | None = None,
        add_colorbar: bool = True,
        **kwargs: Any,
    ) -> Axes:
        """Plot as 2d."""
        if "time" not in self.da.dims:
            raise ValueError(
                "Not possible without time axis. DataArray only has 1 dimension."
            )
        fig, ax = self._get_fig_ax(ax, figsize)
        if title is not None:
            ax.set_title(title)
        pos = ax.imshow(self.da.values, **kwargs)
        if add_colorbar:
            fig.colorbar(pos, ax=ax, label=label or self._label_txt())
        return ax

    def pcolormesh(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        label: str | None = None,
        add_colorbar: bool = True,
        **kwargs: Any,
    ) -> Axes:
        """Plot multiple lines as 2d color plot."""
        if "time" not in self.da.dims:
            raise ValueError(
                "Not possible without time axis. DataArray only has 1 dimension."
            )
        fig, ax = self._get_fig_ax(ax, figsize)
        if title is not None:
            ax.set_title(title)
        pos = ax.pcolormesh(
            self.da.geometry.x,
            self.da.time,
            self.da.values,
            shading="nearest",
            **kwargs,
        )
        if add_colorbar:
            fig.colorbar(pos, label=label or self._label_txt())
        ax.set_xlabel(self.da.geometry.dims[0])
        ax.set_ylabel("time")
        return ax

    def _lines(self, ax: Axes, title: str | None = None, **kwargs: Any) -> Axes:
        """x-lines - one per timestep."""
        if title is not None:
            ax.set_title(title)
        elif self.da.n_timesteps == 1:
            ax.set_title(f"{self.da.time[0]}")
        ax.plot(self.da.geometry.x, self.da.values.T, **kwargs)
        ax.set_xlabel(self.da.geometry.dims[0])
        ax.set_ylabel(self._label_txt())
        return ax


class DataArrayPlotterGrid2D(DataArrayPlotter):
    """Plot a DataArray with a Grid2D geometry.

    If DataArray has multiple time steps, the first step will be plotted.

    Examples
    --------
    ```{python}
    import mikeio
    da = mikeio.read("../data/gebco_sound.dfs2")["Elevation"]
    da.plot()
    ```

    """

    def __call__(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        label: str | None = None,
        add_colorbar: bool = True,
        **kwargs: Any,
    ) -> Axes:
        return self.pcolormesh(
            ax,
            figsize=figsize,
            title=title,
            label=label,
            add_colorbar=add_colorbar,
            **kwargs,
        )

    def contour(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        """Plot data as contour lines.

        Examples
        --------
        ```{python}
        da = mikeio.read("../data/gebco_sound.dfs2")["Elevation"]
        da.plot.contour()
        ```

        """
        _, ax = self._get_fig_ax(ax, figsize)

        x, y = self._get_x_y()
        da = self.da.isel(time=0) if "time" in self.da.dims else self.da

        pos = ax.contour(x, y, da.values, **kwargs)
        # fig.colorbar(pos, label=self._label_txt())
        ax.clabel(pos, fmt="%1.2f", inline=1, fontsize=9)
        self._set_aspect_and_labels(ax, self.da.geometry)
        if title is not None:
            ax.set_title(title)
        return ax

    def contourf(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        label: str | None = None,
        add_colorbar: bool = True,
        **kwargs: Any,
    ) -> Axes:
        """Plot data as filled contours.

        Examples
        --------
        ```{python}
        da = mikeio.read("../data/gebco_sound.dfs2")["Elevation"]
        da.plot.contourf()
        ```

        """
        fig, ax = self._get_fig_ax(ax, figsize)

        x, y = self._get_x_y()
        da = self.da.isel(time=0) if "time" in self.da.dims else self.da

        label = label if label is not None else self._label_txt()

        pos = ax.contourf(x, y, da.values, **kwargs)
        if add_colorbar:
            fig.colorbar(pos, label=label, pad=0.01)
        self._set_aspect_and_labels(ax, self.da.geometry)
        if title is not None:
            ax.set_title(title)
        return ax

    def pcolormesh(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        label: str | None = None,
        add_colorbar: bool = True,
        **kwargs: Any,
    ) -> Axes:
        """Plot data as coloured patches.

        Examples
        --------
        ```{python}
        da = mikeio.read("../data/gebco_sound.dfs2")["Elevation"]
        da.plot.pcolormesh()
        ```

        """
        fig, ax = self._get_fig_ax(ax, figsize)

        xn, yn = self._get_xn_yn()
        da = self.da.isel(time=0) if "time" in self.da.dims else self.da

        label = label if label is not None else self._label_txt()

        pos = ax.pcolormesh(xn, yn, da.values, **kwargs)
        if add_colorbar:
            fig.colorbar(pos, label=label, pad=0.01)
        self._set_aspect_and_labels(ax, self.da.geometry)
        if title is not None:
            ax.set_title(title)
        return ax

    def _get_x_y(self) -> tuple[np.ndarray, np.ndarray]:
        x = self.da.geometry.x
        y = self.da.geometry.y
        return x, y

    def _get_xn_yn(self) -> tuple[np.ndarray, np.ndarray]:
        xn = self.da.geometry._centers_to_nodes(self.da.geometry.x)
        yn = self.da.geometry._centers_to_nodes(self.da.geometry.y)
        return xn, yn

    @staticmethod
    def _set_aspect_and_labels(ax: Axes, geometry: Any) -> None:
        xlabel, ylabel = geometry._axis_labels
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        aspect = geometry._plot_aspect
        if aspect is not None:
            ax.set_aspect(aspect)


class DataArrayPlotterFM(DataArrayPlotter):
    """Plot a DataArray with a GeometryFM geometry.

    If DataArray has multiple time steps, the first step will be plotted.

    If DataArray is 3D the surface layer will be plotted.

    Examples
    --------
    ```{python}
    import mikeio
    da = mikeio.read("../data/HD2D.dfsu")["Surface elevation"]
    da.plot()
    ```

    """

    def __call__(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        label: str | None = None,
        add_colorbar: bool = True,
        cmap: Colormap | str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        levels: int | Sequence[float] | None = None,
        show_mesh: bool = False,
        show_outline: bool = True,
        **kwargs: Any,
    ) -> Axes:
        """Plot data as coloured patches, one per element."""
        ax = self._get_ax(ax, figsize)
        return self._plot_FM_map(
            ax,
            "patch",
            title=title,
            label=label,
            add_colorbar=add_colorbar,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            levels=levels,
            show_mesh=show_mesh,
            show_outline=show_outline,
            **kwargs,
        )

    def pcolormesh(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        label: str | None = None,
        add_colorbar: bool = True,
        cmap: Colormap | str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        levels: int | Sequence[float] | None = None,
        show_mesh: bool = False,
        show_outline: bool = True,
        **kwargs: Any,
    ) -> Axes:
        """Plot data as coloured patches, one per element.

        Examples
        --------
        ```{python}
        da = mikeio.read("../data/HD2D.dfsu")["Surface elevation"]
        da.plot.pcolormesh()
        ```

        """
        ax = self._get_ax(ax, figsize)
        return self._plot_FM_map(
            ax,
            "patch",
            title=title,
            label=label,
            add_colorbar=add_colorbar,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            levels=levels,
            show_mesh=show_mesh,
            show_outline=show_outline,
            **kwargs,
        )

    def contour(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        label: str | None = None,
        cmap: Colormap | str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        levels: int | Sequence[float] | None = None,
        show_mesh: bool = False,
        show_outline: bool = True,
        **kwargs: Any,
    ) -> Axes:
        """Plot data as contour lines.

        Examples
        --------
        ```{python}
        da = mikeio.read("../data/HD2D.dfsu")["Surface elevation"]
        da.plot.contour()
        ```

        """
        ax = self._get_ax(ax, figsize)
        return self._plot_FM_map(
            ax,
            "contour",
            title=title,
            label=label,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            levels=levels,
            show_mesh=show_mesh,
            show_outline=show_outline,
            **kwargs,
        )

    def contourf(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        label: str | None = None,
        add_colorbar: bool = True,
        cmap: Colormap | str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        levels: int | Sequence[float] | None = None,
        show_mesh: bool = False,
        show_outline: bool = True,
        **kwargs: Any,
    ) -> Axes:
        """Plot data as filled contours.

        Examples
        --------
        ```{python}
        da = mikeio.read("../data/HD2D.dfsu")["Surface elevation"]
        da.plot.contourf()
        ```

        """
        ax = self._get_ax(ax, figsize)
        return self._plot_FM_map(
            ax,
            "contourf",
            title=title,
            label=label,
            add_colorbar=add_colorbar,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            levels=levels,
            show_mesh=show_mesh,
            show_outline=show_outline,
            **kwargs,
        )

    def mesh(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        """Plot mesh only.

        Examples
        --------
        ```{python}
        da = mikeio.read("../data/HD2D.dfsu")["Surface elevation"]
        da.plot.mesh()
        ```

        """
        geom = self.da.geometry
        if geom.is_layered:
            geom = geom.to_2d_geometry()
        return geom.plot.mesh(
            ax=ax,
            figsize=figsize,
            title=title if title is not None else "Mesh",
            **kwargs,
        )

    def outline(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        """Plot domain outline.

        Examples
        --------
        ```{python}
        da = mikeio.read("../data/HD2D.dfsu")["Surface elevation"]
        da.plot.outline()
        ```

        """
        geom = self.da.geometry
        if geom.is_layered:
            geom = geom.to_2d_geometry()
        return geom.plot.outline(
            ax=ax,
            figsize=figsize,
            title=title if title is not None else "Outline",
            **kwargs,
        )

    def _plot_FM_map(
        self,
        ax: Axes,
        plot_type: Literal["patch", "contour", "contourf"],
        *,
        title: str | None = None,
        label: str | None = None,
        add_colorbar: bool = True,
        cmap: Colormap | str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        levels: int | Sequence[float] | None = None,
        show_mesh: bool = False,
        show_outline: bool = True,
        **kwargs: Any,
    ) -> Axes:
        da = self.da.isel(time=0) if "time" in self.da.dims else self.da

        default_title = f"{self.da.time[0]}"
        if da.geometry.is_layered:
            warnings.warn(
                "Plotting layered data implicitly selects the surface layer. "
                "This will become an error in a future version. "
                "Use da.sel(layers='top').plot() instead.",
                FutureWarning,
                stacklevel=4,
            )
            da = da.sel(layers="top")
            default_title = "Surface, " + default_title

        if label is None:
            label = self._label_txt()
        if title is None:
            title = default_title

        return _plot_map(
            geometry=da.geometry,
            z=da.values,
            ax=ax,
            plot_type=plot_type,
            title=title,
            label=label,
            add_colorbar=add_colorbar,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            levels=levels,
            show_mesh=show_mesh,
            show_outline=show_outline,
            **kwargs,
        )


class DataArrayPlotterFMVerticalColumn(DataArrayPlotter):
    """Plot a DataArray with a GeometryFMVerticalColumn geometry.


    Examples
    --------
    ```{python}
    import mikeio
    ds = mikeio.read("../data/oresund_sigma_z.dfsu")
    dsp = ds.sel(x=333934.1, y=6158101.5)
    da = dsp["Temperature"]
    da.plot()
    ```
    ```{python}
    da.plot(extrapolate=False, marker='o')
    ```
    ```{python}
    da.plot.pcolormesh()
    ```

    """

    def __call__(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        ax = self._get_ax(ax, figsize)
        return self.line(ax, title=title, **kwargs)

    def line(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        extrapolate: bool = True,
        **kwargs: Any,
    ) -> Axes:
        """Plot data as vertical lines."""
        ax = self._get_ax(ax, figsize)
        return self._line(ax, title=title, extrapolate=extrapolate, **kwargs)

    def _line(
        self,
        ax: Axes,
        show_legend: bool | None = None,
        extrapolate: bool = True,
        title: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        import matplotlib.pyplot as plt

        if title is not None:
            ax.set_title(title)

        if show_legend is None:
            show_legend = len(self.da.time) < 10

        values = self.da.to_numpy()
        zn = self.da.z.nodes
        if extrapolate:
            ze = self.da.geometry._calc_zee(zn)
            values = self.da.geometry._interp_values(zn, values, ze)
        else:
            ze = self.da.geometry.calc_ze(zn)

        ax.plot(values.T, ze.T, label=self.da.time, **kwargs)

        ax.set_xlabel(self._label_txt())
        ax.set_ylabel("z")

        if show_legend:
            plt.legend()

        return ax

    def pcolormesh(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        label: str | None = None,
        add_colorbar: bool = True,
        **kwargs: Any,
    ) -> Axes:
        """Plot data as coloured patches."""
        fig, ax = self._get_fig_ax(ax, figsize)
        ze = self.da.geometry.calc_ze()
        pos = ax.pcolormesh(
            self.da.time,
            ze,
            self.da.values.T,
            shading="nearest",
            **kwargs,
        )
        if add_colorbar:
            fig.colorbar(pos, label=label or self._label_txt())
        ax.set_xlabel("time")
        fig.autofmt_xdate()
        ax.set_ylabel("z (static)")
        if title is not None:
            ax.set_title(title)
        return ax


class DataArrayPlotterFMVerticalProfile(DataArrayPlotter):
    """Plot a DataArray with a 2DV GeometryFMVerticalProfile geometry.

    If DataArray has multiple time steps, the first step will be plotted.

    Examples
    --------
    ```{python}
    import mikeio
    da = mikeio.read("../data/oresund_vertical_slice.dfsu")["Temperature"]
    da.plot()
    ```
    ```{python}
    da.plot.hist()
    ```

    """

    def __call__(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        label: str | None = None,
        add_colorbar: bool = True,
        **kwargs: Any,
    ) -> Axes:
        ax = self._get_ax(ax, figsize)
        return self._plot_transect(
            ax=ax,
            title=title,
            label=label,
            add_colorbar=add_colorbar,
            **kwargs,
        )

    def _plot_transect(
        self,
        ax: Axes,
        *,
        title: str | None = None,
        label: str | None = None,
        add_colorbar: bool = True,
        **kwargs: Any,
    ) -> Axes:
        if label is None:
            label = self._label_txt()
        if title is None:
            title = self.da.time[0]
        da = self.da.isel(time=0) if "time" in self.da.dims else self.da
        g = da.geometry
        return _plot_vertical_profile(
            node_coordinates=g.node_coordinates,
            element_table=g.element_table,
            values=da.values,
            zn=da.z.nodes,
            is_geo=g.is_geo,
            ax=ax,
            label=label,
            title=title,
            add_colorbar=add_colorbar,
            **kwargs,
        )


class DataArrayPlotterPointSpectrum(DataArrayPlotter):
    """Plot a point spectrum, e.g. da.plot() on a spectral DataArray."""

    def __call__(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        label: str | None = None,
        add_colorbar: bool = True,
        r_as_periods: bool = True,
        **kwargs: Any,
    ) -> Axes:
        if self.da.geometry.n_frequencies > 0 and self.da.geometry.n_directions > 0:
            return self._plot_2dspectrum(
                ax,
                "contourf",
                figsize=figsize,
                title=title,
                label=label,
                add_colorbar=add_colorbar,
                r_as_periods=r_as_periods,
                **kwargs,
            )
        elif self.da.geometry.n_frequencies == 0:
            return self._plot_dirspectrum(ax=ax, figsize=figsize, title=title, **kwargs)
        elif self.da.geometry.n_directions == 0:
            return self._plot_freqspectrum(
                ax=ax, figsize=figsize, title=title, **kwargs
            )
        else:
            raise ValueError("Spectrum could not be plotted")

    def pcolormesh(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        label: str | None = None,
        add_colorbar: bool = True,
        r_as_periods: bool = True,
        **kwargs: Any,
    ) -> Axes:
        """Plot the 2d spectrum as coloured patches."""
        return self._plot_2dspectrum(
            ax,
            "patch",
            figsize=figsize,
            title=title,
            label=label,
            add_colorbar=add_colorbar,
            r_as_periods=r_as_periods,
            **kwargs,
        )

    def contour(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        label: str | None = None,
        add_colorbar: bool = True,
        r_as_periods: bool = True,
        **kwargs: Any,
    ) -> Axes:
        """Plot the 2d spectrum as contour lines."""
        return self._plot_2dspectrum(
            ax,
            "contour",
            figsize=figsize,
            title=title,
            label=label,
            add_colorbar=add_colorbar,
            r_as_periods=r_as_periods,
            **kwargs,
        )

    def contourf(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        label: str | None = None,
        add_colorbar: bool = True,
        r_as_periods: bool = True,
        **kwargs: Any,
    ) -> Axes:
        """Plot the 2d spectrum as filled contours."""
        return self._plot_2dspectrum(
            ax,
            "contourf",
            figsize=figsize,
            title=title,
            label=label,
            add_colorbar=add_colorbar,
            r_as_periods=r_as_periods,
            **kwargs,
        )

    def _plot_freqspectrum(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        ax = self._plot_1dspectrum(  # type: ignore
            self.da.geometry.frequencies, ax=ax, figsize=figsize, title=title, **kwargs
        )
        ax.set_xlabel("frequency [Hz]")
        ax.set_ylabel("directionally integrated energy [m*m*s]")
        return ax

    def _plot_dirspectrum(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        ax = self._plot_1dspectrum(  # type: ignore
            self.da.geometry.directions, ax=ax, figsize=figsize, title=title, **kwargs
        )
        ax.set_xlabel("directions [degrees]")
        ax.set_ylabel("directional spectral energy [m*m*s]")
        return ax

    def _plot_1dspectrum(
        self,
        x_values: np.ndarray,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        ax = self._get_ax(ax, figsize)
        da = self.da.isel(time=0) if "time" in self.da.dims else self.da

        if "linestyle" not in kwargs:
            kwargs["linestyle"] = "-"
        if "marker" not in kwargs:
            kwargs["marker"] = "."

        if title is None:
            title = self._get_title()
        ax.set_title(title)

        ax.plot(x_values, da.values, **kwargs)
        return ax

    def _plot_2dspectrum(
        self,
        ax: Axes | None,
        plot_type: str,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        label: str | None = None,
        add_colorbar: bool = True,
        r_as_periods: bool = True,
        **kwargs: Any,
    ) -> Axes:
        da = self.da.isel(time=0) if "time" in self.da.dims else self.da

        if figsize is None:
            figsize = (7, 7)
        if label is None:
            label = self._label_txt()
        if title is None:
            title = self._get_title()

        return plot_2dspectrum(
            da.values,
            frequencies=self.da.geometry.frequencies,
            directions=self.da.geometry.directions,
            plot_type=plot_type,
            ax=ax,
            figsize=figsize,
            title=title,
            label=label,
            add_colorbar=add_colorbar,
            r_as_periods=r_as_periods,
            **kwargs,
        )

    def _get_title(self) -> str:
        txt = f"{self.da.time[0]}"
        x, y = self.da.geometry.x, self.da.geometry.y
        if x is not None and y is not None:
            if np.abs(x) < 400 and np.abs(y) < 90:
                txt = txt + f", (x, y) = ({x:.5f}, {y:.5f})"
            else:
                txt = txt + f", (x, y) = ({x:.1f}, {y:.1f})"
        return txt


def _calc_Hm0(da: DataArray) -> DataArray:
    """Calculate Hm0 from spectral DataArray for plotting."""
    from ..spatial import GeometryFMLineSpectrum, GeometryFMAreaSpectrum

    Hm0 = calc_Hm0_from_spectrum(
        da.to_numpy(),
        da.geometry.frequencies,
        da.geometry.directions,
        tail=True,
    )
    item = ItemInfo(EUMType.Significant_wave_height)
    g = da.geometry
    geometry: Any = GeometryUndefined()

    if isinstance(g, GeometryFMLineSpectrum):
        geometry = Grid1D(
            nx=g.n_nodes,
            dx=1.0,
            node_coordinates=g.node_coordinates,
        )
    elif isinstance(g, GeometryFMAreaSpectrum):
        geometry = GeometryFM2D(
            node_coordinates=g.node_coordinates,
            codes=g.codes,
            node_ids=g.node_ids,
            projection=g.projection_string,
            element_table=g.element_table,
            element_ids=g.element_ids,
        )

    from . import DataArray as DA

    return DA(
        data=Hm0,
        time=da.time,
        item=item,
        geometry=geometry,
        dt=da._dt,
    )


class DataArrayPlotterLineSpectrum(DataArrayPlotterGrid1D):
    """Plot significant wave height along a line of spectra."""

    def __init__(self, da: DataArray) -> None:
        if da.n_timesteps > 1:
            Hm0 = _calc_Hm0(da[0])
        else:
            Hm0 = _calc_Hm0(da)
        super().__init__(Hm0)


class DataArrayPlotterAreaSpectrum(DataArrayPlotterFM):
    """Plot significant wave height on a mesh of spectra."""

    def __init__(self, da: DataArray) -> None:
        if da.n_timesteps > 1:
            Hm0 = _calc_Hm0(da[0])
        else:
            Hm0 = _calc_Hm0(da)
        super().__init__(Hm0)


class DatasetPlotter:
    """Class for plotting scatter plots from datasets."""

    def __init__(self, ds: Dataset) -> None:
        self.ds = ds

    def __call__(
        self, *, figsize: tuple[float, float] | None = None, **kwargs: Any
    ) -> Axes:
        """Plot multiple DataArrays as time series (only possible dfs0-type data)."""
        if self.ds.dims == ("time",):
            df = self.ds.to_dataframe()
            return df.plot(figsize=figsize, **kwargs)
        else:
            raise ValueError(
                "Could not plot Dataset. Try plotting one of its DataArrays instead..."
            )

    @staticmethod
    def _get_fig_ax(
        ax: Axes | None = None, figsize: tuple[float, float] | None = None
    ) -> tuple[Figure, Axes]:
        import matplotlib.pyplot as plt

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = plt.gcf()
        return fig, ax

    def scatter(
        self,
        x: str | int,
        y: str | int,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = None,
        **kwargs: Any,
    ) -> Axes:
        """Plot data from two DataArrays against each other in a scatter plot.

        Parameters
        ----------
        x : str or int
            Identifier for first DataArray
        y : str or int
            Identifier for second DataArray
        ax: matplotlib.axes, optional
            Adding to existing axis, instead of creating new fig
        figsize: (float, float), optional
            specify size of figure
        title: str, optional
            axes title
        **kwargs: Any
            additional kwargs will be passed to ax.scatter()

        Returns
        -------
        <matplotlib.axes>

        Examples
        --------
        ```{python}
        import mikeio
        ds = mikeio.read("../data/oresund_sigma_z.dfsu")
        ds.plot.scatter(x="Salinity", y="Temperature", title="S-vs-T")
        ```

        ```{python}
        ds.plot.scatter(x=0, y=1, figsize=(9,9), marker='*')
        ```

        """
        _, ax = self._get_fig_ax(ax, figsize)
        if title is not None:
            ax.set_title(title)
        xval = self.ds[x].values.ravel()
        yval = self.ds[y].values.ravel()
        ax.scatter(xval, yval, **kwargs)

        ax.set_xlabel(self._label_txt(self.ds[x]))
        ax.set_ylabel(self._label_txt(self.ds[y]))
        return ax

    @staticmethod
    def _label_txt(da: DataArray) -> str:
        return f"{da.name} [{da.unit.name}]"


__all__ = [
    "Plotter",
    "DataArrayPlotter",
    "DataArrayPlotterGrid1D",
    "DataArrayPlotterGrid2D",
    "DataArrayPlotterFM",
    "DataArrayPlotterFMVerticalColumn",
    "DataArrayPlotterFMVerticalProfile",
    "DataArrayPlotterPointSpectrum",
    "DataArrayPlotterLineSpectrum",
    "DataArrayPlotterAreaSpectrum",
    "DatasetPlotter",
]
