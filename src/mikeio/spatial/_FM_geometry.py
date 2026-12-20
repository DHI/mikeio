from __future__ import annotations
from functools import cached_property
from pathlib import Path
from typing import (
    Any,
    Literal,
    Mapping,
    Protocol,
    Sequence,
    TYPE_CHECKING,
    Union,
)
import warnings


import numpy as np
from numpy.typing import NDArray
from mikecore.DfsuFile import DfsuFileType
from mikecore.eum import eumQuantity
from mikecore.MeshBuilder import MeshBuilder
from scipy.spatial import KDTree

from ..eum import EUMType, EUMUnit
from ..exceptions import OutsideModelDomainError
from .._interpolation import Interpolant
from ._FM_plot import (
    _drop_overridden_aliases,
    _get_node_centered_data,
    _plot_map,
    BoundaryPolygons,
    Polygon,
    _to_polygons,  # TODO remove
)
from ._geometry import Geometry0D, GeometryPoint2D, _Geometry, _geographic_aspect

from ._grid_geometry import Grid2D
from ._distance import xy_to_bbox
from .._path import normalize_output_path


if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap
    from numpy.typing import ArrayLike


# Distance tolerance for Hanging nodes, relative to the length of the Face
_HANGING_NODE_TOLERANCE = 1e-6


class SupportsGeoInterface(Protocol):
    """A geometry exposing `__geo_interface__`, e.g. a shapely Polygon."""

    @property
    def __geo_interface__(self) -> Mapping[str, Any]: ...


Area = Union[
    Sequence[float],
    Sequence[tuple[float, float]],
    SupportsGeoInterface,
]


class GeometryFMPlotter:
    """Plot GeometryFM.

    Examples
    --------
    ```{python}
    import mikeio

    ds = mikeio.read("../data/FakeLake.dfsu")
    g = ds.geometry
    g.plot()
    ```

    """

    def __init__(self, geometry: GeometryFM2D) -> None:
        self.g = geometry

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
        """Plot bathymetry as coloured patches."""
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
        """Plot bathymetry as contour lines.

        Examples
        --------
        ```{python}
        g.plot.contour()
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
        """Plot bathymetry as filled contours.

        Examples
        --------
        ```{python}
        g.plot.contourf()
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

    @staticmethod
    def _get_ax(
        ax: Axes | None = None,
        figsize: tuple[float, float] | None = None,
    ) -> Axes:
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=figsize)
        return ax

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
        if title is None:
            title = "Bathymetry"

        return _plot_map(
            geometry=self.g,
            plot_kind=plot_type,
            ax=ax,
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
        title: str | None = "Mesh",
        **kwargs: Any,
    ) -> Axes:
        """Plot mesh only.

        Examples
        --------
        ```{python}
        g.plot.mesh()
        ```

        """
        # TODO this must be a duplicate, delegate

        from matplotlib.collections import PatchCollection  # type: ignore

        ax = self._get_ax(ax=ax, figsize=figsize)
        ax.set_aspect(self.g._plot_aspect)

        patches = _to_polygons(self.g.node_coordinates, self.g.element_table)
        collection_kwargs: dict[str, Any] = {
            "edgecolor": "0.6",
            "facecolor": "none",
            "linewidths": 0.3,
        }
        _drop_overridden_aliases(
            collection_kwargs,
            kwargs,
            {
                "edgecolors": "edgecolor",
                "facecolors": "facecolor",
                "linewidth": "linewidths",
            },
        )
        collection_kwargs.update(kwargs)
        fig_obj = PatchCollection(patches, **collection_kwargs)
        ax.add_collection(fig_obj)
        self.outline(ax=ax, title=None)
        if title is not None:
            ax.set_title(title)
        ax = self._set_plot_limits(ax)
        xlabel, ylabel = self.g._axis_labels
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        return ax

    def outline(
        self,
        ax: Axes | None = None,
        *,
        figsize: tuple[float, float] | None = None,
        title: str | None = "Outline",
        **kwargs: Any,
    ) -> Axes:
        """Plot domain outline.

        Examples
        --------
        ```{python}
        g.plot.outline()
        ```

        """
        ax = self._get_ax(ax=ax, figsize=figsize)
        ax.set_aspect(self.g._plot_aspect)

        kwargs.setdefault("color", "0.4")
        kwargs.setdefault("linewidth", 1.2)
        for exterior in self.g.boundary_polygons.exteriors:
            ax.plot(*exterior.xy.T, **kwargs)
        for interior in self.g.boundary_polygons.interiors:
            ax.plot(*interior.xy.T, **kwargs)
        if title is not None:
            ax.set_title(title)
        ax = self._set_plot_limits(ax)
        return ax

    def boundary_nodes(
        self,
        ax: Axes | None = None,
        *,
        boundary_names: Sequence[str] | None = None,
        figsize: tuple[float, float] | None = None,
        title: str | None = "Boundary nodes",
        **kwargs: Any,
    ) -> Axes:
        """Plot mesh boundary nodes and their code values.

        Examples
        --------
        ```{python}
        g.plot.boundary_nodes()
        ```

        """
        ax = self._get_ax(ax=ax, figsize=figsize)
        ax.set_aspect(self.g._plot_aspect)

        nc = self.g.node_coordinates
        c = self.g.codes
        valid_codes = list(set(self.g.codes))
        boundary_codes = [code for code in valid_codes if code > 0]

        if boundary_names is not None:
            if len(boundary_codes) != len(boundary_names):
                raise Exception(
                    f"Number of boundary names ({len(boundary_names)}) inconsistent with number of boundaries ({len(boundary_codes)})"
                )
            user_defined_labels = dict(zip(boundary_codes, boundary_names))

        for code in boundary_codes:
            xn = nc[c == code, 0]
            yn = nc[c == code, 1]
            if boundary_names is None:
                label = f"Code {code}"
            else:
                label = user_defined_labels[code]
            ax.plot(xn, yn, ".", label=label, **kwargs)

        ax.legend()
        if title is not None:
            ax.set_title(title)
        ax = self._set_plot_limits(ax)
        return ax

    def _set_plot_limits(self, ax: Axes) -> Axes:
        bbox = xy_to_bbox(self.g.node_coordinates)
        xybuf = 6e-3 * (bbox.right - bbox.left)
        ax.set_xlim(bbox.left - xybuf, bbox.right + xybuf)
        ax.set_ylim(bbox.bottom - xybuf, bbox.top + xybuf)
        return ax


class _GeometryFM(_Geometry):
    # Submesh type from the dfsu header, written back as read. Informative
    # only: Hanging nodes are found from the geometry, never from this value.
    _submesh_type: int | None = None

    def __init__(
        self,
        *,
        node_coordinates: ArrayLike,
        element_table: ArrayLike,
        projection: str,
        codes: np.ndarray | None = None,
        dfsu_type: DfsuFileType,
        element_ids: np.ndarray | None = None,
        node_ids: np.ndarray | None = None,
        validate: bool = True,
        reindex: bool = False,
    ) -> None:
        super().__init__(projection=projection)
        self.node_coordinates = np.asarray(node_coordinates)

        n_nodes = len(self.node_coordinates)
        self._codes = (
            np.zeros((n_nodes,), dtype=int) if codes is None else np.asarray(codes)
        )

        self._node_ids = (
            np.arange(len(self._codes)) if node_ids is None else np.asarray(node_ids)
        )

        self._type = dfsu_type

        self.element_table, self._element_ids = self._check_elements(
            element_table=element_table,  # type: ignore
            element_ids=element_ids,
            validate=validate,
        )

        if reindex:
            self._reindex()

    @property
    def _plot_aspect(self) -> Literal["equal"] | float:
        if self.is_geo:
            return _geographic_aspect(self.node_coordinates[:, 1])
        return "equal"

    def _calc_element_coordinates(self) -> NDArray[np.floating]:
        element_table = self.element_table
        node_coords = self.node_coordinates

        ec = np.array([node_coords[e.astype(int)].mean(axis=0) for e in element_table])

        return ec

    def _check_elements(
        self,
        element_table: np.ndarray | list[Sequence[int] | np.ndarray],
        element_ids: np.ndarray | None = None,
        validate: bool = True,
    ) -> tuple[Any, Any]:
        if validate:
            max_node_id = self._node_ids.max()
            try:
                table = np.asarray(element_table)
            except ValueError:
                table = None  # ragged table: mesh with mixed element types
            if table is not None and table.dtype != object and table.ndim == 2:
                if table.size > 0 and table.max() > max_node_id:
                    raise ValueError(
                        f"Element table has node # {table.max()}. Max node id: {max_node_id}"
                    )
                element_table = table
            else:
                for i, e in enumerate(element_table):
                    if not isinstance(e, np.ndarray):
                        e = np.asarray(e)
                        element_table[i] = e

                    if e.max() > max_node_id:
                        raise ValueError(
                            f"Element table has node # {e.max()}. Max node id: {max_node_id}"
                        )

        if element_ids is None:
            element_ids = np.arange(len(element_table))
        element_ids = np.asarray(element_ids)

        # TODO make sure return type is np.ndarray
        return element_table, element_ids

    def _reindex(self) -> None:
        new_node_ids = np.arange(self.n_nodes)
        new_element_ids = np.arange(self.n_elements)
        node_dict = dict(zip(self._node_ids, new_node_ids))
        for eid in range(self.n_elements):
            elem_nodes = self.element_table[eid]
            new_elem_nodes = np.zeros_like(elem_nodes)
            for jn, idx in enumerate(elem_nodes):
                new_elem_nodes[jn] = node_dict[idx]
            self.element_table[eid] = new_elem_nodes

        self._node_ids = new_node_ids
        self._element_ids = new_element_ids

    @property
    def dims(self) -> tuple[str, ...]:
        """Named array dimensions of data on this geometry."""
        return ("element",)

    @property
    def is_spectral(self) -> bool:
        return False

    @property
    def n_nodes(self) -> int:
        """Number of nodes."""
        return len(self._node_ids)

    @property
    def node_ids(self) -> np.ndarray:
        """Node ids (0-based)."""
        return self._node_ids

    @property
    def n_elements(self) -> int:
        """Number of elements."""
        return len(self._element_ids)

    @property
    def element_ids(self) -> np.ndarray:
        """Element ids (0-based)."""
        return self._element_ids

    @cached_property
    def element_coordinates(self) -> np.ndarray:
        """Center coordinates of each element."""
        return self._calc_element_coordinates()

    @cached_property
    def max_nodes_per_element(self) -> int:
        """The maximum number of nodes for an element."""
        maxnodes = 0
        for local_nodes in self.element_table:
            n = len(local_nodes)
            if n > maxnodes:
                maxnodes = n
        return maxnodes

    @property
    def codes(self) -> np.ndarray:
        """Node codes of all nodes (0=water, 1=land, 2...=open boundaries)."""
        return self._codes

    @codes.setter
    def codes(self, v: np.ndarray) -> None:
        if len(v) != self.n_nodes:
            raise ValueError(f"codes must have length of nodes ({self.n_nodes})")
        self._codes = np.array(v, dtype=np.int32)

    @property
    def boundary_codes(self) -> list[int]:
        """Unique list of boundary codes."""
        valid = list(set(self.codes))
        return [code for code in valid if code > 0]

    def __eq__(self, value: Any) -> bool:
        # this is not an exhaustive check, but should be sufficient for most cases

        if self.__class__ != value.__class__:
            return False

        if self.projection != value.projection:
            return False

        if not np.array_equal(self.node_coordinates, value.node_coordinates):
            return False

        return True

    def __repr__(self) -> str:
        return (
            f"Flexible Mesh Geometry: {self._type.name}\n"
            f"number of nodes: {self.n_nodes}\n"
            f"number of elements: {self.n_elements}\n"
            f"projection: {self.projection_string}"
        )


class GeometryFM2D(_GeometryFM):
    """Flexible 2d mesh geometry.

    Attributes
    ----------
    node_coordinates : np.ndarray
        N-by-3 array of node (x, y, z) coordinates.
    element_table
        For each element, the 0-based indices of its nodes.
    projection_string : str
        Projection string (e.g. "LONG/LAT" or a WKT/UTM string).
    plot : GeometryFMPlotter
        Plotting accessor for the geometry (bathymetry, mesh, outline, ...).

    """

    def __init__(
        self,
        node_coordinates: ArrayLike,
        element_table: ArrayLike,
        codes: np.ndarray | None = None,
        projection: str = "LONG/LAT",
        dfsu_type: DfsuFileType = DfsuFileType.Dfsu2D,  # Reasonable default?
        element_ids: np.ndarray | None = None,
        node_ids: np.ndarray | None = None,
        validate: bool = True,
        reindex: bool = False,
    ) -> None:
        super().__init__(
            node_coordinates=node_coordinates,
            element_table=element_table,  # type: ignore
            codes=codes,
            projection=projection,
            dfsu_type=dfsu_type,
            element_ids=element_ids,
            node_ids=node_ids,
            validate=validate,
            reindex=reindex,
        )

        self.plot = GeometryFMPlotter(self)

    def __str__(self) -> str:
        return f"{self._type.name} ({self.n_elements} elements, {self.n_nodes} nodes)"

    @staticmethod
    def _point_in_polygon(xn: np.ndarray, yn: np.ndarray, xp: float, yp: float) -> bool:
        """Check for each side in the polygon that the point is on the correct side."""
        for j in range(len(xn) - 1):
            if (yn[j + 1] - yn[j]) * (xp - xn[j]) + (-xn[j + 1] + xn[j]) * (
                yp - yn[j]
            ) > 0:
                return False
        # Check closing edge (last vertex → first vertex)
        if (yn[0] - yn[-1]) * (xp - xn[-1]) + (-xn[0] + xn[-1]) * (yp - yn[-1]) > 0:
            return False
        return True

    @staticmethod
    def _area_is_bbox(area: object) -> bool:
        # four numbers; four (x, y) pairs is a polygon
        return (
            isinstance(area, Sequence | np.ndarray)
            and len(area) == 4
            and all(np.isscalar(v) for v in area)
        )

    @staticmethod
    def _area_is_polygon(area: Sequence[tuple[float, float]] | Sequence[float]) -> bool:
        polygon = np.array(area)
        return polygon.ndim == 2 and polygon.shape[1] == 2

    @property
    def geometry2d(self) -> GeometryFM2D:
        """The 2d horizontal geometry (returns self for 2d geometries)."""
        return self

    @property
    def is_layered(self) -> bool:
        """Type is layered dfsu (3d, vertical profile or vertical column)."""
        return False

    @property
    def is_spectral(self) -> bool:
        """Type is spectral dfsu (point, line or area spectrum)."""
        return self._type in (
            DfsuFileType.DfsuSpectral0D,
            DfsuFileType.DfsuSpectral1D,
            DfsuFileType.DfsuSpectral2D,
        )

    @property
    def is_tri_only(self) -> bool:
        """Does the mesh consist of triangles only."""
        return self.max_nodes_per_element == 3 or self.max_nodes_per_element == 6

    @cached_property
    def _tree2d(self) -> KDTree:
        xy = self.element_coordinates[:, :2]
        return KDTree(xy)

    def find_nearest_elements(
        self,
        x: float | np.ndarray,
        y: float | np.ndarray | None = None,
        n_nearest: int = 1,
        return_distances: bool = False,
    ) -> Any:
        """Find index of nearest elements (optionally for a list).

        Parameters
        ----------
        x: float or array(float)
            X coordinate(s) (easting or longitude)
        y: float or array(float)
            Y coordinate(s) (northing or latitude)
        n_nearest : int, optional
            return this many (horizontally) nearest points for
            each coordinate set, default=1
        return_distances : bool, optional
            should the horizontal distances to each point be returned?
            default=False

        Returns
        -------
        np.array
            element ids of nearest element(s)
        np.array, optional
            horizontal distances

        Examples
        --------
        >>> g = dfs.geometry
        >>> id = g.find_nearest_elements(3, 4)
        >>> ids = g.find_nearest_elements([3, 8], [4, 6])
        >>> ids = g.find_nearest_elements(xy)
        >>> ids = g.find_nearest_elements(3, 4, n_nearest=4)
        >>> ids, d = g.find_nearest_elements(xy, return_distances=True)


        See Also
        --------
        find_index : find element indicies for points or an area

        """
        idx, d2d = self._find_n_nearest_2d_elements(x, y, n=n_nearest)

        if return_distances:
            return idx, d2d

        return idx

    def get_2d_interpolant(
        self,
        xy: np.ndarray,
        n_nearest: int = 5,
        extrapolate: bool = False,
        p: int = 2,
        radius: float | None = None,
    ) -> Interpolant:
        """IDW interpolant for list of coordinates.

        Parameters
        ----------
        xy : array-like
            x,y coordinates of new points
        n_nearest : int, optional
            number of nearest elements used for IDW, by default 5
        extrapolate : bool, optional
            allow extrapolation, by default False
        p : float, optional
            power of inverse distance weighting, default=2
        radius: float, optional
            an alternative to extrapolate=False,
            only include elements within radius

        Returns
        -------
        Interpolant
            element ids and weights

        """
        xy = np.atleast_2d(xy)
        ids, dists = self._find_n_nearest_2d_elements(xy, n=n_nearest)
        weights = np.ones(dists.shape)

        if n_nearest == 1 and not extrapolate:
            weights[~self.contains(xy)] = np.nan
        elif n_nearest > 1:
            weights = Interpolant.from_distances(dists, p=p)
            if not extrapolate:
                weights[~self.contains(xy), :] = np.nan
        else:
            ValueError("n_nearest must be at least 1")

        if radius is not None:
            weights[dists > radius] = np.nan

        return Interpolant(ids, weights)

    def _find_n_nearest_2d_elements(
        self, x: float | np.ndarray, y: float | np.ndarray | None = None, n: int = 1
    ) -> tuple[Any, Any]:
        # TODO return arguments in the same order than KDTree.query?

        if n > self.n_elements:
            raise ValueError(
                f"Cannot find {n} nearest! Number of elements: {self.n_elements}"
            )

        if y is None:
            p = x
            if (not np.isscalar(x)) and (np.ndim(x) == 2):
                p = x[:, 0:2]  # type: ignore
        else:
            p = np.array((x, y)).T
        d, elem_id = self._tree2d.query(p, k=n)
        return elem_id, d

    def _find_element_2d(self, coords: np.ndarray) -> Any:
        """Index of the Element that contains each point.

        Elements are closed: a point on a Face shared by several Elements is
        found in the one with the nearest centre. Most points are in one of
        the Elements with the nearest centres; only the points that are not
        are searched among all Elements that can reach them.
        """
        points_outside = []

        coords = np.atleast_2d(coords)
        nc = self.node_coordinates

        n_few = min(self.n_elements, 2)
        few_nearest, _ = self._find_n_nearest_2d_elements(coords, n=n_few)
        # one column per neighbour, also for a mesh of a single Element
        few_nearest = np.reshape(few_nearest, (len(coords), n_few))
        ids = few_nearest[:, 0].copy()  # first guess

        for k in range(len(ids)):
            # step 1: is nearest element = element containing point?
            nodes = self.element_table[ids[k]]
            element_found = self._point_in_polygon(
                nc[nodes, 0], nc[nodes, 1], coords[k, 0], coords[k, 1]
            )

            # step 2: if not, then try second nearest point
            if not element_found and self.n_elements > 1:
                candidate = few_nearest[k, 1]
                assert np.isscalar(candidate)
                nodes = self.element_table[candidate]
                element_found = self._point_in_polygon(
                    nc[nodes, 0], nc[nodes, 1], coords[k, 0], coords[k, 1]
                )
                ids[k] = few_nearest[k, 1]

            # step 3: if not, then try with *many* more points
            if not element_found and self.n_elements > 1:
                many_nearest, _ = self._find_n_nearest_2d_elements(
                    coords[k, :],
                    n=min(self.n_elements, 10),
                )
                for p in many_nearest[2:]:  # we have already tried the two first above
                    nodes = self.element_table[p]
                    element_found = self._point_in_polygon(
                        nc[nodes, 0], nc[nodes, 1], coords[k, 0], coords[k, 1]
                    )
                    if element_found:
                        ids[k] = p
                        break

            if not element_found:
                points_outside.append(k)

        # step 4: small or thin Elements can crowd out the nearest centres,
        # e.g. beside a coarse Face with Hanging nodes; try every Element
        # that reaches the point
        if len(points_outside) > 0:
            found = self._find_element_2d_exhaustive(coords[points_outside])
            ids[points_outside] = found
            points_outside = [k for k, e in zip(points_outside, found) if e < 0]

        if len(points_outside) > 0:
            raise OutsideModelDomainError(  # type: ignore
                x=coords[points_outside, 0],
                y=coords[points_outside, 1],
                indices=points_outside,
            )

        return ids

    @cached_property
    def _element_radius(self) -> np.ndarray:
        """Distance from each Element's centre to its furthest Node."""
        n_nodes = np.array([len(el) for el in self.element_table])
        nodes = np.concatenate([np.asarray(el) for el in self.element_table])
        centres = np.repeat(self.element_coordinates[:, :2], n_nodes, axis=0)
        distance = np.hypot(*(self.node_coordinates[nodes, :2] - centres).T)
        starts = np.concatenate([[0], np.cumsum(n_nodes)[:-1]])
        # slack for rounding: a point on a Node is at exactly the radius
        return np.maximum.reduceat(distance, starts) * (1 + 1e-9) + 1e-12

    @cached_property
    def _trees_by_radius(self) -> list[tuple[np.ndarray, KDTree, float]]:
        """Element ids, a KDTree of their centres and their largest radius.

        One group per power of 2 of the radius, so that a few large
        Elements do not make every search reach far among small ones.
        """
        radius = self._element_radius
        group = np.floor(np.log2(radius / radius.min())).astype(int)
        ec = self.element_coordinates[:, :2]
        trees = []
        for g in np.unique(group):
            ids = np.flatnonzero(group == g)
            trees.append((ids, KDTree(ec[ids]), float(radius[ids].max())))
        return trees

    def _find_element_2d_exhaustive(self, coords: np.ndarray) -> np.ndarray:
        """Index of the Element that contains each point, -1 for none.

        An Element can contain a point only if the point is within the
        Element's radius of its centre. Those candidates are tried in order
        of distance, so the nearest centre wins on a shared Face.
        """
        nc = self.node_coordinates
        ec = self.element_coordinates[:, :2]
        radius = self._element_radius
        reach = [
            [ids[r] for r in tree.query_ball_point(coords, r=r_max)]
            for ids, tree, r_max in self._trees_by_radius
        ]
        found = np.full(len(coords), -1, dtype=int)
        for k in range(len(coords)):
            candidates = np.concatenate([r[k] for r in reach]).astype(int)
            distance = np.hypot(*(ec[candidates] - coords[k]).T)
            near = distance <= radius[candidates]
            for e in candidates[near][np.argsort(distance[near], kind="stable")]:
                nodes = self.element_table[e]
                if self._point_in_polygon(
                    nc[nodes, 0], nc[nodes, 1], coords[k, 0], coords[k, 1]
                ):
                    found[k] = e
                    break
        return found

    def get_overset_grid(
        self,
        dx: float | None = None,
        dy: float | None = None,
        nx: int | None = None,
        ny: int | None = None,
        buffer: float = 0.0,
    ) -> Grid2D:
        """Get a 2d grid that covers the domain by specifying spacing or shape.

        Parameters
        ----------
        dx : float or (float, float), optional
            grid resolution in x-direction (or in x- and y-direction)
        dy : float, optional
            grid resolution in y-direction
        nx : int, optional
            number of points in x-direction, by default None,
            (the value will be inferred)
        ny : int, optional
            number of points in y-direction, by default None,
            (the value will be inferred)
        buffer : float, optional
            positive to make the area larger, default=0
            can be set to a small negative value to avoid NaN
            values all around the domain.

        Returns
        -------
        <mikeio.Grid2D>
            2d grid

        """
        nc = self.node_coordinates
        bbox = xy_to_bbox(nc, buffer=buffer)
        return Grid2D(bbox=bbox, dx=dx, dy=dy, nx=nx, ny=ny, projection=self.projection)

    def get_element_area(self) -> np.ndarray:
        """Calculate the horizontal area of each element.

        Returns
        -------
        np.array(float)
            areas in m2

        """
        n_elements = self.n_elements

        # Node coordinates
        xn = self.node_coordinates[:, 0]
        yn = self.node_coordinates[:, 1]

        area = np.empty(n_elements)
        xcoords = np.empty(8)
        ycoords = np.empty(8)

        for j in range(n_elements):
            nodes = self.element_table[j]
            n_nodes = len(nodes)

            for i in range(n_nodes):
                nidx = nodes[i]
                xcoords[i] = xn[nidx]
                ycoords[i] = yn[nidx]

            # ab : edge vector corner a to b
            abx = xcoords[1] - xcoords[0]
            aby = ycoords[1] - ycoords[0]

            # ac : edge vector corner a to c
            acx = xcoords[2] - xcoords[0]
            acy = ycoords[2] - ycoords[0]

            isquad = False
            if n_nodes > 3:
                isquad = True
                # ad : edge vector corner a to d
                adx = xcoords[3] - xcoords[0]
                ady = ycoords[3] - ycoords[0]

            # if geographical coords, convert all length to meters
            if self.is_geo:
                earth_radius = 6366707.0
                deg_to_rad = np.pi / 180.0
                earth_radius_deg_to_rad = earth_radius * deg_to_rad

                # Y on element centers
                Ye = np.sum(ycoords[:n_nodes]) / n_nodes
                cosYe = np.cos(np.deg2rad(Ye))

                abx = earth_radius_deg_to_rad * abx * cosYe
                aby = earth_radius_deg_to_rad * aby
                acx = earth_radius_deg_to_rad * acx * cosYe
                acy = earth_radius_deg_to_rad * acy
                if isquad:
                    adx = earth_radius_deg_to_rad * adx * cosYe
                    ady = earth_radius_deg_to_rad * ady

            # calculate area in m2
            area[j] = 0.5 * (abx * acy - aby * acx)
            if isquad:
                area[j] = area[j] + 0.5 * (acx * ady - acy * adx)

        return np.abs(area)

    @cached_property
    def boundary_polylines(self) -> BoundaryPolygons:
        warnings.warn(
            "boundary_polylines is renamed to boundary_polygons", FutureWarning
        )
        return self._get_boundary_polygons()

    @cached_property
    def boundary_polygons(self) -> BoundaryPolygons:
        """Lists of polygons defining domain outline."""
        return self._get_boundary_polygons()

    @cached_property
    def _conforming_element_table(self) -> list[NDArray[np.int64]] | None:
        """Element table with each Hanging node as an extra Node of its Element.

        None when there are no Hanging nodes.
        """
        return _insert_hanging_nodes(self.node_coordinates, self.element_table)

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Test if a list of points are contained by mesh.

        Parameters
        ----------
        points : array-like n-by-2
            x,y-coordinates of n points to be tested

        Returns
        -------
        bool array
            True for points inside, False otherwise

        """
        points = np.atleast_2d(points)

        return self.boundary_polygons.contains(points)

    def __contains__(self, pt: np.ndarray) -> bool:
        return self.contains(pt)[0]

    def _get_boundary_polygons_uncategorized(self) -> list[list[np.int64]]:
        """Construct closed polygons for all boundary faces."""
        boundary_faces = self._get_boundary_faces()
        face_remains = boundary_faces.copy()
        polygons = []
        while face_remains.shape[0] > 1:
            n0 = face_remains[:, 0]
            n1 = face_remains[:, 1]
            polyline = [n0[0], n1[0]]
            index_to_delete = [0]
            count = 0
            end_points = face_remains[0, 1]
            while True:
                next_point_index = np.where(n0 == end_points)
                if next_point_index[0].size != 0:
                    polyline.append(face_remains[next_point_index[0][0], 1])
                    index_to_delete.append(next_point_index[0][0])
                    end_points = polyline[-1]
                count += 1
                if count > face_remains.shape[0] or polyline[0] == end_points:
                    break

            face_remains = np.delete(face_remains, index_to_delete, axis=0)
            polygons.append(polyline)
        return polygons

    def _get_boundary_polygons(self) -> BoundaryPolygons:
        """Get boundary polylines and categorize as inner or outer by assessing the signed area."""
        polygons = self._get_boundary_polygons_uncategorized()

        interiors = []
        exteriors = []

        for polygon in polygons:
            polygon_np = np.asarray(polygon)
            xy = self.node_coordinates[polygon_np, 0:2]
            poly = Polygon(xy)
            if poly.area > 0:
                exteriors.append(poly)
            else:
                interiors.append(poly)

        return BoundaryPolygons(exteriors=exteriors, interiors=interiors)

    def _get_boundary_faces(self) -> np.ndarray:
        """Faces that occur once, with Hanging nodes taken into account."""
        conforming = self._conforming_element_table
        element_table = self.element_table if conforming is None else conforming
        faces, _, _ = _faces(*_to_connectivity(element_table))
        _, first, counts = np.unique(
            _face_keys(faces), return_index=True, return_counts=True
        )
        # in the order of their sorted Node pair, as before
        return faces[first[counts == 1]]

    def isel(
        self, idx: Sequence[int] | int, keepdims: bool = False, **kwargs: Any
    ) -> GeometryFM2D | GeometryPoint2D:
        """Export a selection of elements to a new geometry.

        Typically not called directly, but by Dataset/DataArray's
        isel() or sel() methods.

        Parameters
        ----------
        idx : list(int)
            collection of element indicies
        keepdims : bool, optional
            Should the original Geometry type be kept (keepdims=True)
            or should it be reduced e.g. to a GeometryPoint2D if possible
            (keepdims=False), by default False
        **kwargs: Any
            Not used

        Returns
        -------
        Geometry
            geometry subset

        See Also
        --------
        find_index : find element indicies for points or an area

        """
        return self.elements_to_geometry(elements=idx, keepdims=keepdims)

    def find_index(
        self,
        x: float | np.ndarray | None = None,
        y: float | np.ndarray | None = None,
        coords: ArrayLike | None = None,
        area: (
            tuple[float, float, float, float] | Sequence[tuple[float, float]] | None
        ) = None,
    ) -> np.ndarray:
        """Find a *set* of element indicies for a number of points or within an area.

        The returned indices returned are the unique, unordered set of element indices that contain the points or area.

        This method will return elements *containing* the argument
        points/area, which is not necessarily the same as the nearest.

        Typically not called directly, but by Dataset/DataArray's
        sel() method.

        Parameters
        ----------
        x: float or array(float)
            X coordinate(s) (easting or longitude)
        y: float or array(float)
            Y coordinate(s) (northing or latitude)
        coords : np.array(float,float), optional
            As an alternative to specifying x, and y individually,
            the argument coords can be used instead.
            (x,y)-coordinates of points to be found,
            by default None
        area : bbox, polygon or shapely geometry, optional
            Area to be selected: a bounding box (left, lower, right, upper),
            a list of (x, y) polygon vertices, or a Polygon or MultiPolygon
            with `__geo_interface__`, holes excluded. Elements are selected when their centre is inside the area or on its boundary.
            By default None

        Returns
        -------
        np.array
            indicies of containing elements

        Raises
        ------
        ValueError
            if any point is outside the domain

        Examples
        --------
        >>> g = dfs.geometry
        >>> id = dfs.find_index(x=3.1, y=4.3)

        See Also
        --------
        isel : get subset geometry for specific indicies
        find_nearest_elements : find nearest instead of containing elements

        """
        if (coords is not None) or (x is not None) or (y is not None):
            if area is not None:
                raise ValueError(
                    "Coordinates and area cannot be provided at the same time!"
                )
            if coords is not None:
                coords = np.atleast_2d(coords)
                xy = coords[:, :2]  # type: ignore
            else:
                xy = np.vstack((x, y)).T  # type: ignore
            idx = self._find_element_2d(coords=xy)
            return idx
        elif area is not None:
            return self._elements_in_area(area)
        else:
            raise ValueError("Provide either coordinates or area")

    def _elements_in_area(self, area: Area) -> np.ndarray:
        """Find 2d element ids of elements inside area."""
        return _points_in_area(self.element_coordinates[:, :2], area)

    def elements_to_geometry(
        self, elements: int | Sequence[int], keepdims: bool = False
    ) -> GeometryFM2D | GeometryPoint2D:
        """Export a selection of elements to a new geometry.

        Parameters
        ----------
        elements : int or list[int]
            Element indices to select
        keepdims : bool
            Keep the geometry as a mesh even for a single element,
            by default False (a single element becomes a point geometry)

        Returns
        -------
        GeometryFM2D or GeometryPoint2D
            Geometry for the selected elements

        """
        if isinstance(elements, (int, np.integer)):
            sel_elements: list[int] = [elements]
        else:
            sel_elements = list(elements)
        if len(sel_elements) == 1 and not keepdims:
            x, y, _ = self.element_coordinates[sel_elements.pop(), :]

            return GeometryPoint2D(x=x, y=y, projection=self.projection)

        # extract information for selected elements

        node_ids, elem_tbl = self._get_nodes_and_table_for_elements(sel_elements)
        node_coords = self.node_coordinates[node_ids]
        codes = self.codes[node_ids]
        elem_ids = self.element_ids[sel_elements]

        geom = GeometryFM2D(
            node_coordinates=node_coords,
            codes=codes,
            node_ids=node_ids,
            projection=self.projection_string,
            element_table=elem_tbl,
            element_ids=elem_ids,
            dfsu_type=self._type,
            reindex=True,
        )
        geom._submesh_type = self._submesh_type
        return geom

    def _get_nodes_and_table_for_elements(
        self, elements: np.ndarray | list[int]
    ) -> tuple[Any, Any]:
        """List of nodes and element table for a list of elements.

        Parameters
        ----------
        elements : np.array(int)
            array of element ids

        Returns
        -------
        np.array(int)
            array of node ids (unique)
        list(list(int))
            element table with a list of nodes for each element

        """
        elem_tbl = np.empty(len(elements), dtype=np.dtype("O"))

        for j, eid in enumerate(elements):
            elem_tbl[j] = np.asarray(self.element_table[eid])

        nodes = np.unique(np.hstack(elem_tbl))  # type: ignore
        return nodes, elem_tbl

    def get_node_centered_data(
        self, data: np.ndarray, extrapolate: bool = True
    ) -> np.ndarray:
        """Node values from Element values, by the pseudo-Laplacian method.

        Where three or more Elements surround a Node, its value is the value
        at the Node of the plane that best fits, by least squares, the Element
        values at the Element centres, so a linear field is reproduced exactly.
        Where fewer Elements surround it, or no plane is defined, it is an
        inverse-distance average. A Node that belongs to no Element gets 0,
        with a warning. The method is that of Holmes & Connell
        (1989), AIAA 89-1932, as implemented in DHI.Mesh.

        Parameters
        ----------
        data : np.array(float)
            one value per Element
        extrapolate : bool, optional
            allow the method to extrapolate, default:True.
            With False, each Element's weight is limited to 0-2, so node
            values stay within the range of the surrounding Element values,
            but a linear field is no longer reproduced exactly. DHI.Mesh
            limits the weights by default.

        Returns
        -------
        np.array(float)
            node-centered data

        """
        return _get_node_centered_data(
            self.node_coordinates,
            self.element_table,
            self.element_coordinates,
            data,
            extrapolate,
            conforming=self._conforming_element_table,
        )

    def to_shapely(self) -> Any:
        """Export mesh as shapely MultiPolygon.

        Returns
        -------
        shapely.geometry.MultiPolygon
            polygons with mesh elements

        """
        from shapely.geometry import (
            MultiPolygon,
            Polygon,
        )  # make sure this import is present

        polygons = [
            Polygon(self.node_coordinates[self.element_table[j], 0:2])
            for j in range(self.n_elements)
        ]
        mp = MultiPolygon(polygons)

        return mp

    def to_mesh(self, outfilename: str | Path) -> None:
        """Export geometry to new mesh file.

        Parameters
        ----------
        outfilename : str
            path to file to be written

        """
        builder = MeshBuilder()
        outfilename = normalize_output_path(outfilename)

        nc = self.node_coordinates
        builder.SetNodes(nc[:, 0], nc[:, 1], nc[:, 2], self.codes)
        # builder.SetNodeIds(geom2d.node_ids+1)
        # builder.SetElementIds(geom2d.elements+1)
        element_table_MZ = [np.asarray(row) + 1 for row in self.element_table]
        builder.SetElements(element_table_MZ)
        builder.SetProjection(self.projection_string)
        quantity = eumQuantity.Create(EUMType.Bathymetry, EUMUnit.meter)
        builder.SetEumQuantity(quantity)
        newMesh = builder.CreateMesh()
        newMesh.Write(outfilename)

    def reduce(self, axis: str | tuple[str, ...]) -> Geometry0D:
        """Return reduced geometry after spatial aggregation."""
        if isinstance(axis, str):
            axis = (axis,)
        if set(axis) != {"element"}:
            raise ValueError(
                f"Cannot reduce GeometryFM2D over {axis}, only 'element' is valid"
            )
        return Geometry0D(projection=self.projection)


def _points_in_area(xy: np.ndarray, area: Area) -> np.ndarray:
    """Indices of the points in xy inside area, boundary included.

    The area is a closed set: a point on its boundary is inside, a point
    strictly inside a hole is outside, and a point on a hole's boundary is
    inside. This rule is the same for every way of writing an area (bbox,
    vertex list, `__geo_interface__`), because each is first converted to
    the same rings and tested by one predicate.
    """
    mask = np.zeros(len(xy), dtype=bool)
    for exterior, holes in _area_to_polygons(area):
        inside = _in_closed_ring(exterior, xy)
        for hole in holes:
            # test only points inside the hole's bounding box; polygons can
            # have thousands of small holes (islands)
            lo, hi = hole.min(axis=0), hole.max(axis=0)
            near = np.flatnonzero(inside & np.all((xy >= lo) & (xy <= hi), axis=1))
            if len(near) > 0:
                inside[near] &= ~_in_open_ring(hole, xy[near])
        mask |= inside
    elements = np.flatnonzero(mask)
    if len(elements) == 0:
        raise ValueError(
            "No elements in selection! Check that the area uses the same "
            "coordinate system as the mesh"
        )
    return elements


_Rings = tuple[np.ndarray, list[np.ndarray]]
"""An exterior ring and its holes, each an (n, 2) array of vertices."""


def _area_to_polygons(area: Area) -> list[_Rings]:
    """Convert every accepted way of writing an area to (exterior, holes) rings."""
    if hasattr(area, "__geo_interface__"):
        if getattr(area, "is_valid", True) is False:
            raise ValueError(
                "'area' is not a valid polygon (e.g. self-intersecting); "
                "repair it first, e.g. with shapely.make_valid"
            )
        geo = area.__geo_interface__
        kind = geo.get("type")
        if kind == "Polygon":
            polygons = [geo["coordinates"]]
        elif kind == "MultiPolygon":
            polygons = geo["coordinates"]
        elif kind in ("Feature", "FeatureCollection"):
            raise ValueError(
                f"'area' must be a single Polygon or MultiPolygon, not a {kind}; "
                "pass one geometry, e.g. gdf.geometry.iloc[0]"
            )
        else:
            raise ValueError(f"'area' must be a Polygon or MultiPolygon, not {kind}")
        result: list[_Rings] = []
        for rings in polygons:
            exterior, *holes = (np.asarray(ring, dtype=float)[:, :2] for ring in rings)
            result.append((exterior, holes))
        return result
    if GeometryFM2D._area_is_bbox(area):
        x0, y0, x1, y1 = np.asarray(area, dtype=float)
        if x0 > x1 or y0 > y1:
            raise ValueError(
                "bbox must be (left, lower, right, upper) with left <= right "
                f"and lower <= upper, got {(x0, y0, x1, y1)}"
            )
        box = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        return [(box, [])]
    if GeometryFM2D._area_is_polygon(area):  # type: ignore[arg-type]
        return [(np.asarray(area, dtype=float), [])]
    raise ValueError("'area' must be bbox [x0,y0,x1,y1] or polygon")


def _in_closed_ring(ring: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Points inside the ring or on its boundary."""
    import matplotlib.path as mp

    # contains_points leaves the boundary undefined, so decide it explicitly
    return mp.Path(ring).contains_points(xy) | _on_ring(ring, xy)


def _in_open_ring(ring: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Points strictly inside the ring, boundary excluded."""
    import matplotlib.path as mp

    return mp.Path(ring).contains_points(xy) & ~_on_ring(ring, xy)


def _on_ring(ring: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Points within a small tolerance of any edge of the (implicitly closed) ring."""
    tol = 1e-9 * max(1.0, float(np.abs(ring).max()))
    on = np.zeros(len(xy), dtype=bool)
    order = np.argsort(xy[:, 0])
    xs = xy[order, 0]
    for (x0, y0), (x1, y1) in zip(ring, np.roll(ring, -1, axis=0)):
        # candidates: points in the edge's x-range (sorted lookup), then y-range
        lo = np.searchsorted(xs, min(x0, x1) - tol, side="left")
        hi = np.searchsorted(xs, max(x0, x1) + tol, side="right")
        idx = order[lo:hi]
        py = xy[idx, 1]
        idx = idx[(py >= min(y0, y1) - tol) & (py <= max(y0, y1) + tol)]
        if len(idx) == 0:
            continue
        px, py = xy[idx, 0] - x0, xy[idx, 1] - y0
        dx, dy = x1 - x0, y1 - y0
        length2 = dx * dx + dy * dy
        t = np.clip((px * dx + py * dy) / length2, 0.0, 1.0) if length2 > 0 else 0.0
        on[idx[(px - t * dx) ** 2 + (py - t * dy) ** 2 <= tol * tol]] = True
    return on


def _insert_hanging_nodes(
    node_coordinates: NDArray[np.floating],
    element_table: np.ndarray | Sequence[ArrayLike],
) -> list[NDArray[np.int64]] | None:
    """Conforming element table: each Hanging node as an extra Node of its Element.

    In a Locally refined mesh a coarse Face (A-C) meets two or more fine
    Faces (A-B, B-C) at Hanging nodes (B). The element table stores the
    coarse Element with Nodes A and C only, so the coarse Face and the fine
    Faces each occur once, like Faces on the domain boundary. Inserting each
    Hanging node into the coarse Element, between the ends of its Face,
    makes every interior Face shared by exactly two Elements again.

    Hanging nodes are found from the node coordinates and the element table
    only, never from the Submesh type (ADR-014).

    Same format as `element_table`: one array of Nodes per Element, in
    counter-clockwise order. Returns None when there are no Hanging nodes.

    Examples
    --------
    A coarse triangle beside two fine triangles. Node 3 is a Hanging node
    on the coarse Face 1-2.

    >>> nc = np.array([[0, 0, 0], [1, 0, 0], [1, 2, 0], [1, 1, 0], [2, 1, 0]])
    >>> table = _insert_hanging_nodes(nc, [[0, 1, 2], [1, 4, 3], [3, 4, 2]])
    >>> table[0]
    array([0, 1, 3, 2])
    >>> _insert_hanging_nodes(nc, [[0, 1, 2]]) is None
    True

    """
    connectivity, n_nodes = _to_connectivity(element_table)
    if n_nodes.size == 0:
        return None

    # Faces that occur once: on the domain boundary, or beside a Hanging node
    faces, element, position = _faces(connectivity, n_nodes)
    _, inverse, counts = np.unique(
        _face_keys(faces), return_inverse=True, return_counts=True
    )
    once = np.flatnonzero(counts[inverse] == 1)
    # A Hanging node makes at least three once-only Faces: the coarse Face
    # and the two fine Faces that meet it
    if once.size < 3:
        return None

    start, end = faces[once, 0], faces[once, 1]
    xy = np.asarray(node_coordinates, dtype=float)[:, :2]
    a, c = xy[start], xy[end]
    d = c - a
    face_length = np.hypot(d[:, 0], d[:, 1])

    # Nodes of once-only Faces within reach of each once-only Face
    candidates = np.unique(np.concatenate([start, end]))
    tree = KDTree(xy[candidates])
    reach = 0.5 * face_length * (1.0 + _HANGING_NODE_TOLERANCE)
    near = tree.query_ball_point(0.5 * (a + c), reach, return_sorted=False)
    n_near = np.fromiter((len(n) for n in near), dtype=np.int64, count=len(near))
    face = np.repeat(np.arange(once.size), n_near)
    node = candidates[np.concatenate(near).astype(np.int64)]

    keep = (node != start[face]) & (node != end[face])
    face, node = face[keep], node[keep]

    # On the Face, strictly between its ends
    ap = xy[node] - a[face]
    df = d[face]
    length = face_length[face]
    t = (ap[:, 0] * df[:, 0] + ap[:, 1] * df[:, 1]) / length**2
    offset = np.abs(df[:, 0] * ap[:, 1] - df[:, 1] * ap[:, 0]) / length
    on_face = (
        (t > _HANGING_NODE_TOLERANCE)
        & (t < 1.0 - _HANGING_NODE_TOLERANCE)
        & (offset <= _HANGING_NODE_TOLERANCE * length)
    )
    if not on_face.any():
        return None
    face, node, t = face[on_face], node[on_face], t[on_face]

    # A Hanging node has a fine Face along the coarse Face: a once-only
    # Face to a Node on the coarse Face. A Node that only touches the coarse
    # Face from outside (the corner of a separate Element) has none.
    from_node = np.concatenate([start, end])
    order = np.argsort(from_node, kind="stable")
    from_node, to_node = from_node[order], np.concatenate([end, start])[order]
    first = np.searchsorted(from_node, node, side="left")
    n_faces = np.searchsorted(from_node, node, side="right") - first
    pair = np.repeat(np.arange(node.size), n_faces)
    k = np.arange(pair.size) - np.repeat(np.cumsum(n_faces) - n_faces, n_faces)
    other = to_node[np.repeat(first, n_faces) + k]
    ao = xy[other] - a[face[pair]]
    df = d[face[pair]]
    length = face_length[face[pair]]
    t_other = (ao[:, 0] * df[:, 0] + ao[:, 1] * df[:, 1]) / length**2
    offset = np.abs(df[:, 0] * ao[:, 1] - df[:, 1] * ao[:, 0]) / length
    along = (
        (t_other > -_HANGING_NODE_TOLERANCE)
        & (t_other < 1.0 + _HANGING_NODE_TOLERANCE)
        & (offset <= _HANGING_NODE_TOLERANCE * length)
    )
    hanging = np.bincount(pair[along], minlength=node.size) > 0
    if not hanging.any():
        return None
    face, node, t = face[hanging], node[hanging], t[hanging]

    # Rebuild only the Elements that get Hanging nodes. Each Hanging node
    # goes after the start Node of its Face, in order along the Face: sort
    # by Element, position, then distance along the Face (0 for the
    # Element's own Nodes).
    entry = once[face]
    refined = np.unique(element[entry])
    own = np.isin(element, refined)
    order = np.lexsort(
        (
            np.concatenate([np.zeros(own.sum()), t]),
            np.concatenate([position[own], position[entry]]),
            np.concatenate([element[own], element[entry]]),
        )
    )
    nodes = np.concatenate([connectivity[own], node])[order]
    sizes = n_nodes[refined] + np.bincount(element[entry])[refined]

    table = [np.asarray(el) for el in element_table]
    for e, el in zip(refined.tolist(), np.split(nodes, np.cumsum(sizes)[:-1])):
        table[e] = el.astype(table[e].dtype)
    return table


def _to_connectivity(
    element_table: np.ndarray | Sequence[ArrayLike],
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """The element table as a dfsu file stores it: Connectivity and No of nodes.

    Connectivity holds the Nodes of all Elements, one Element after the
    other; No of nodes holds the number of Nodes of each Element.
    """
    n_elements = len(element_table)
    n_nodes = np.fromiter(
        (len(el) for el in element_table),  # type: ignore[arg-type]
        dtype=np.int64,
        count=n_elements,
    )
    if n_elements == 0:
        return np.zeros(0, dtype=np.int64), n_nodes
    connectivity = np.concatenate([np.asarray(el) for el in element_table])
    return connectivity.astype(np.int64), n_nodes


def _faces(
    connectivity: NDArray[np.int64], n_nodes: NDArray[np.int64]
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Faces as (start, end) Node pairs, with their Element and position.

    Face `j` of an Element runs from its Node `j` to Node `j + 1`.
    """
    element = np.repeat(np.arange(n_nodes.size, dtype=np.int64), n_nodes)
    first = np.cumsum(n_nodes) - n_nodes
    position = np.arange(connectivity.size, dtype=np.int64) - first[element]
    following = position + 1
    following[following == n_nodes[element]] = 0
    end = connectivity[first[element] + following]
    return np.column_stack([connectivity, end]), element, position


def _face_keys(faces: NDArray[np.int64]) -> NDArray[np.int64]:
    """One integer per Face, the same in both directions."""
    lo = faces.min(axis=1)
    hi = faces.max(axis=1)
    return lo * (int(hi.max(initial=0)) + 1) + hi
