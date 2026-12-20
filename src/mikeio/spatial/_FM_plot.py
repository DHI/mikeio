from __future__ import annotations

import warnings

from dataclasses import dataclass
from typing import Any, Literal, Sequence, TYPE_CHECKING

from numpy.typing import ArrayLike, NDArray
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PatchCollection
from matplotlib.colors import Colormap, Normalize
from matplotlib.figure import Figure
from matplotlib.tri import Triangulation
import numpy as np
from scipy.sparse import csr_matrix

from ._distance import relative_cumulative_distance

if TYPE_CHECKING:
    from ._FM_geometry import GeometryFM2D


# Smallest triangle area when splitting an Element, relative to the Element
_MIN_RELATIVE_AREA = 1e-6

MESH_COL = "0.95"
MESH_COL_DARK = "0.6"


@dataclass
class Polygon:
    xy: NDArray

    @property
    def area(self) -> float:
        """Signed area of the polygon."""
        return (
            np.dot(self.xy[:, 1], np.roll(self.xy[:, 0], 1))
            - np.dot(self.xy[:, 0], np.roll(self.xy[:, 1], 1))
        ) * 0.5


@dataclass
class BoundaryPolygons:
    exteriors: list[Polygon]
    interiors: list[Polygon]

    @property
    def lines(self) -> list[Polygon]:
        """All boundary polygons, exteriors followed by interiors."""
        return self.exteriors + self.interiors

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
        import matplotlib.path as mp  # type: ignore

        exterior = self.exteriors[0]
        cnts = mp.Path(exterior.xy).contains_points(points)

        if len(self.exteriors) > 1:
            # in case of several dis-joint outer domains
            for exterior in self.exteriors[1:]:
                in_domain = mp.Path(exterior.xy).contains_points(points)
                cnts = np.logical_or(cnts, in_domain)

        # subtract any holes
        for interior in self.interiors:
            in_hole = mp.Path(interior.xy).contains_points(points)
            cnts = np.logical_and(cnts, ~in_hole)

        return cnts


def _drop_overridden_aliases(
    defaults: dict[str, Any],
    overrides: dict[str, Any],
    aliases: dict[str, str],
) -> None:
    """Drop default keys whose matplotlib alias is supplied in overrides."""
    for alias, canonical in aliases.items():
        if alias in overrides and canonical in defaults:
            del defaults[canonical]


def _plot_map(
    geometry: GeometryFM2D,
    z: np.ndarray | None = None,
    plot_kind: Literal[
        "patch", "mesh_only", "shaded", "contour", "contourf", "outline_only"
    ] = "patch",
    title: str | None = None,
    label: str | None = None,
    cmap: Colormap | str | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    levels: int | Sequence[float] | None = None,
    show_mesh: bool = False,
    show_outline: bool = True,
    figsize: tuple[float, float] | None = None,
    ax: Axes | None = None,
    add_colorbar: bool = True,
    **kwargs: Any,
) -> Axes:
    """Plot unstructured data and/or mesh, mesh outline."""
    import matplotlib.pyplot as plt
    import matplotlib

    for removed in ("plot_type", "n_refinements"):
        if removed in kwargs:
            raise TypeError(f"unexpected keyword argument {removed!r}")

    plot_type = plot_kind
    VALID_PLOT_TYPES = (
        "mesh_only",
        "outline_only",
        "contour",
        "contourf",
        "patch",
        "shaded",
    )
    if plot_type not in VALID_PLOT_TYPES:
        ok_list = ", ".join(VALID_PLOT_TYPES)
        raise Exception(f"plot_type {plot_type} unknown! ({ok_list})")

    cmap = cmap or matplotlib.colormaps["viridis"]

    nc = geometry.node_coordinates
    ec = geometry.element_coordinates
    element_table = geometry.element_table
    conforming = geometry._conforming_element_table
    boundary_polylines = geometry.boundary_polygons.lines

    if ((vmin is not None) or (vmax is not None)) and (
        levels is not None and not np.isscalar(levels)
    ):
        raise ValueError(
            "vmin/vmax cannot be provided together with non-integer levels"
        )

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    ax.set_aspect(geometry._plot_aspect)
    xlabel, ylabel = geometry._axis_labels
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if plot_type == "outline_only":
        _plot_outline_only(ax, boundary_polylines)
        return ax

    if plot_type == "mesh_only":
        _plot_mesh_only(ax, nc, element_table)
        return ax

    # At this point we are sure that we are plotting some data, at least bathymetry
    if z is None:
        z = ec[:, 2]
        label = label or "Bathymetry (m)"

    assert len(z) == ec.shape[0]

    label = label or ""

    vmin, vmax, cmap, cmap_norm, cmap_ScMappable, levels = _set_colormap_levels(
        cmap, vmin, vmax, levels, z
    )
    cbar_extend = _cbar_extend(z, vmin, vmax)

    if plot_type == "patch":
        fig_obj: Any = _plot_patch(
            ax, nc, element_table, show_mesh, cmap, cmap_norm, z, vmin, vmax, **kwargs
        )

    else:
        # do node-based triangular plot
        mesh_linewidth = 0.0
        # Elements with Hanging nodes are split into triangles for the plot,
        # so draw the mesh from the element table instead
        tri_mesh = conforming is None and _is_tri_only(element_table)
        if show_mesh and tri_mesh:
            mesh_linewidth = 0.4
        triang, zn = _get_tris(nc, element_table, ec, z, conforming=conforming)
        # Node values can lie beyond the Element values; extend the colours
        # to them, or contourf leaves those areas unfilled
        cbar_extend = _cbar_extend(zn, vmin, vmax)

        if plot_type == "shaded":
            ax.triplot(triang, lw=mesh_linewidth, color=MESH_COL)
            tripcolor_kwargs: dict[str, Any] = {
                "edgecolors": "face",
                "cmap": cmap,
                "vmin": vmin,
                "vmax": vmax,
                "linewidths": 0.3,
                "shading": "gouraud",
            }
            _drop_overridden_aliases(
                tripcolor_kwargs,
                kwargs,
                {"edgecolor": "edgecolors", "linewidth": "linewidths"},
            )
            tripcolor_kwargs.update(kwargs)
            fig_obj = ax.tripcolor(triang, zn, **tripcolor_kwargs)

        elif plot_type == "contour":
            ax.triplot(triang, lw=mesh_linewidth, color=MESH_COL_DARK)
            contour_kwargs: dict[str, Any] = {
                "levels": levels,
                "linewidths": [1.2],
                "cmap": cmap,
                "norm": cmap_norm,
            }
            _drop_overridden_aliases(
                contour_kwargs, kwargs, {"linewidth": "linewidths"}
            )
            contour_kwargs.update(kwargs)
            fig_obj = ax.tricontour(triang, zn, **contour_kwargs)
            ax.clabel(fig_obj, fmt="%1.2f", inline=1, fontsize=9)
            ax.set_title(label)
            add_colorbar = False

        elif plot_type == "contourf":
            ax.triplot(triang, lw=mesh_linewidth, color=MESH_COL)
            contourf_kwargs: dict[str, Any] = {
                "levels": levels,
                "cmap": cmap,
                "norm": cmap_norm,
                "extend": cbar_extend,
                "vmin": vmin,
                "vmax": vmax,
            }
            contourf_kwargs.update(kwargs)
            fig_obj = ax.tricontourf(triang, zn, **contourf_kwargs)

        if show_mesh and not tri_mesh:
            _add_non_tri_mesh(ax, nc, element_table, plot_type)

    if show_outline:
        _add_outline(ax, boundary_polylines)

    if add_colorbar:
        _add_colorbar(ax, cmap_ScMappable, fig_obj, label, levels, cbar_extend)

    _set_plot_limits(ax, nc)

    if title:
        ax.set_title(title)

    return ax


def _set_colormap_levels(
    cmap: Colormap | str,
    vmin: float | None,
    vmax: float | None,
    levels: int | Sequence[float] | np.ndarray | None,
    z: np.ndarray,
) -> tuple[float, float, Colormap, Normalize, ScalarMappable, np.ndarray]:
    import matplotlib
    import matplotlib.cm as cm
    import matplotlib.colors as mplc

    vmin = np.nanmin(z) if vmin is None else vmin
    vmax = np.nanmax(z) if vmax is None else vmax

    if vmin == vmax:
        vmin = vmin - 0.1
        vmax = vmin + 0.2

    cmap_norm = None
    cmap_ScMappable = None
    if levels is not None:
        if np.isscalar(levels):
            n_levels = levels
            levels = np.linspace(vmin, vmax, n_levels)  # type: ignore
        else:
            n_levels = len(levels)  # type: ignore
            vmin = min(levels)  # type: ignore
            vmax = max(levels)  # type: ignore

        levels = np.array(levels)

        if isinstance(cmap, str):
            cmap = matplotlib.colormaps[cmap]
        cmap_norm = mplc.BoundaryNorm(levels, cmap.N)
        cmap_ScMappable = cm.ScalarMappable(cmap=cmap, norm=cmap_norm)

    if levels is None:
        levels = np.linspace(vmin, vmax, 10)

    return vmin, vmax, cmap, cmap_norm, cmap_ScMappable, levels  # type: ignore


def _set_plot_limits(ax: Axes, nc: np.ndarray) -> None:
    xmin, xmax = nc[:, 0].min(), nc[:, 0].max()
    ymin, ymax = nc[:, 1].min(), nc[:, 1].max()

    xybuf = 6e-3 * (xmax - xmin)
    ax.set_xlim(xmin - xybuf, xmax + xybuf)
    ax.set_ylim(ymin - xybuf, ymax + xybuf)


def _plot_mesh_only(ax: Axes, nc: np.ndarray, element_table: np.ndarray) -> None:
    from matplotlib.collections import PatchCollection

    patches = _to_polygons(nc, element_table)
    fig_obj = PatchCollection(
        patches, edgecolor=MESH_COL_DARK, facecolor="none", linewidths=0.3
    )
    ax.add_collection(fig_obj)


def _plot_outline_only(ax: Axes, boundary_polylines: list[Polygon]) -> Axes:
    _add_outline(ax, boundary_polylines)
    return ax


def _plot_patch(
    ax: Axes,
    nc: np.ndarray,
    element_table: np.ndarray,
    show_mesh: bool,
    cmap: Colormap,
    cmap_norm: Normalize,
    z: np.ndarray,
    vmin: float,
    vmax: float,
    **kwargs: Any,
) -> PatchCollection:
    patches = _to_polygons(nc, element_table)

    if show_mesh:
        edgecolor = MESH_COL
        linewidth = 0.4
    else:
        edgecolor = "face"
        linewidth = None

    collection_kwargs: dict[str, Any] = {
        "cmap": cmap,
        "norm": cmap_norm,
        "edgecolor": edgecolor,
        "linewidths": linewidth,
    }
    _drop_overridden_aliases(
        collection_kwargs,
        kwargs,
        {"edgecolors": "edgecolor", "linewidth": "linewidths"},
    )
    collection_kwargs.update(kwargs)
    fig_obj = PatchCollection(patches, **collection_kwargs)

    fig_obj.set_array(z)
    fig_obj.set_clim(vmin, vmax)
    ax.add_collection(fig_obj)

    return fig_obj


def _get_tris(
    nc: np.ndarray,
    element_table: np.ndarray,
    ec: np.ndarray,
    z: np.ndarray,
    conforming: list[NDArray[np.int64]] | None = None,
) -> tuple[Triangulation, np.ndarray]:
    import matplotlib.tri as tri

    if conforming is None:
        elem_table = _create_tri_only_element_table(element_table)
    else:
        elem_table = _triangulate_conforming(nc, element_table, conforming)
    triang = tri.Triangulation(nc[:, 0], nc[:, 1], elem_table)

    zn = _get_node_centered_data(nc, element_table, ec, z, conforming=conforming)

    return triang, zn


def _add_colorbar(
    ax: Axes,
    cmap_ScMappable: ScalarMappable,
    fig_obj: Figure,
    label: str,
    levels: np.ndarray,
    cbar_extend: str,
) -> None:
    from mpl_toolkits.axes_grid1 import make_axes_locatable  # type: ignore

    cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05)
    cmap_sm = cmap_ScMappable if cmap_ScMappable else fig_obj

    ax.figure.colorbar(
        cmap_sm,  # type: ignore
        label=label,
        cax=cax,
        ticks=levels,
        boundaries=levels,
        extend=cbar_extend,
    )


def _add_non_tri_mesh(
    ax: Axes, nc: np.ndarray, element_table: np.ndarray, plot_type: str
) -> None:
    # if mesh is not tri only, we need to add it manually on top
    from matplotlib.collections import PatchCollection

    patches = _to_polygons(nc, element_table)
    mesh_linewidth = 0.4
    if plot_type == "contour":
        mesh_col = MESH_COL_DARK
    else:
        mesh_col = MESH_COL
    p = PatchCollection(
        patches,
        edgecolor=mesh_col,
        facecolor="none",
        linewidths=mesh_linewidth,
    )
    ax.add_collection(p)


def _add_outline(ax: Axes, boundary_polylines: list[Polygon]) -> None:
    for line in boundary_polylines:
        ax.plot(*line.xy.T, color="0.4", linewidth=1.2)


def _is_tri_only(element_table: np.ndarray) -> bool:
    return max([len(el) for el in element_table]) == 3


def _to_polygons(node_coordinates: np.ndarray, element_table: np.ndarray) -> list[Any]:
    from matplotlib.patches import Polygon

    polygons = []

    for j in range(len(element_table)):
        nodes = element_table[j]
        pcoords = np.empty([len(nodes), 2])
        for i in range(len(nodes)):
            nidx = nodes[i]
            pcoords[i, :] = node_coordinates[nidx, 0:2]

        polygon = Polygon(pcoords, closed=True)
        polygons.append(polygon)
    return polygons


def _triangulate_conforming(
    node_coordinates: NDArray[np.floating],
    element_table: np.ndarray | Sequence[ArrayLike],
    conforming: np.ndarray | Sequence[ArrayLike],
) -> NDArray[np.int64]:
    """Split each Element of the conforming element table into triangles.

    None of the triangles has zero area. A quad without Hanging nodes is
    split as `0-1-2` and `2-3-0`. An Element with Hanging nodes is fanned
    out from a Hanging node that is alone on its Face; when there is none,
    it is split by ear clipping.
    """
    # deferred: _FM_geometry imports this module (#1127)
    from ._FM_geometry import _to_connectivity

    xy = np.asarray(node_coordinates, dtype=float)[:, :2]
    connectivity, n_nodes = _to_connectivity(conforming)
    original, original_n_nodes = _to_connectivity(element_table)
    element = np.repeat(np.arange(n_nodes.size), n_nodes)
    refined = n_nodes != original_n_nodes

    # A Hanging node is a Node of a refined conforming Element that is not a
    # Node of the Element in the element table
    in_refined = refined[element]
    original_element = np.repeat(np.arange(n_nodes.size), original_n_nodes)
    original_in_refined = refined[original_element]
    key = int(max(connectivity.max(), original.max())) + 1
    hanging = np.zeros(connectivity.size, dtype=bool)
    hanging[in_refined] = ~np.isin(
        element[in_refined] * key + connectivity[in_refined],
        original_element[original_in_refined] * key + original[original_in_refined],
    )

    first = np.zeros(n_nodes.size, dtype=np.int64)
    np.cumsum(n_nodes[:-1], out=first[1:])
    plain = first[~refined & (n_nodes == 3)]
    quads = connectivity[first[~refined & (n_nodes == 4)][:, None] + np.arange(4)]
    tris = [
        connectivity[plain[:, None] + np.arange(3)],
        quads[:, [0, 1, 2]],
        quads[:, [2, 3, 0]],
    ]

    unsplit: list[int] = []
    for n in np.unique(n_nodes[refined]).tolist():
        elements = np.flatnonzero(refined & (n_nodes == n))
        entries = first[elements][:, None] + np.arange(n)
        on_face = hanging[entries]
        alone = on_face & ~np.roll(on_face, 1, axis=1) & ~np.roll(on_face, -1, axis=1)
        apex = np.argmax(alone, axis=1)
        fan = (apex[:, None, None] + _fan(n)) % n
        fan_nodes = connectivity[np.take_along_axis(entries[:, None, :], fan, axis=2)]
        area = _signed_area(xy[fan_nodes])
        ok = alone.any(axis=1) & np.all(
            area > _MIN_RELATIVE_AREA * area.sum(axis=1, keepdims=True), axis=1
        )
        tris.append(fan_nodes[ok].reshape(-1, 3))
        unsplit.extend(elements[~ok].tolist())

    if np.any(~refined & (n_nodes > 4)):
        raise ValueError("Only triangles and quads can be split into triangles")

    for e in unsplit:
        tris.append(_ear_clip(xy, connectivity[first[e] : first[e] + n_nodes[e]]))
    return np.concatenate(tris).astype(np.int64)


def _fan(n: int) -> NDArray[np.int64]:
    """Triangles fanned out from position 0 of an n-sided polygon."""
    i = np.arange(1, n - 1)
    return np.column_stack([np.zeros_like(i), i, i + 1])


def _signed_area(tri_xy: NDArray[np.floating]) -> NDArray[np.floating]:
    """Signed area of triangles given as (..., 3, 2) coordinates."""
    ab = tri_xy[..., 1, :] - tri_xy[..., 0, :]
    ac = tri_xy[..., 2, :] - tri_xy[..., 0, :]
    return 0.5 * (ab[..., 0] * ac[..., 1] - ab[..., 1] * ac[..., 0])


def _ear_clip(xy: NDArray[np.floating], nodes: NDArray[np.int64]) -> NDArray[np.int64]:
    """Triangles of a convex polygon with Nodes on its sides, none with zero area.

    Only a Node where the polygon turns can be clipped, and only when the
    rest of the polygon keeps a non-zero area.
    """
    remaining = nodes.tolist()
    total = abs(_signed_area(xy[np.asarray(remaining)][_fan(len(remaining))]).sum())
    tris: list[list[int]] = []
    while len(remaining) > 3:
        for k in range(len(remaining)):
            ear = [remaining[k - 1], remaining[k], remaining[(k + 1) % len(remaining)]]
            rest = remaining[:k] + remaining[k + 1 :]
            ear_area = _signed_area(xy[ear])
            rest_area = _signed_area(xy[np.asarray(rest)][_fan(len(rest))]).sum()
            if (
                ear_area > _MIN_RELATIVE_AREA * total
                and rest_area > _MIN_RELATIVE_AREA * total
            ):
                tris.append(ear)
                remaining = rest
                break
        else:  # a degenerate Element: keep a fan rather than fail
            break
    tris.extend(np.asarray(remaining)[_fan(len(remaining))].tolist())
    return np.asarray(tris, dtype=np.int64)


def _create_node_element_matrix(
    element_table: np.ndarray | Sequence[np.ndarray], num_nodes: int
) -> csr_matrix:
    if isinstance(element_table, np.ndarray) and element_table.ndim == 2:
        row_ind = element_table.ravel()
        col_ind = np.repeat(np.arange(element_table.shape[0]), element_table.shape[1])
    else:
        # deferred: _FM_geometry imports this module (#1127)
        from ._FM_geometry import _to_connectivity

        row_ind, n_nodes = _to_connectivity(element_table)
        col_ind = np.repeat(np.arange(n_nodes.size), n_nodes)
    n_elements = len(element_table)
    data = np.ones(len(row_ind), dtype=int)
    connectivity_matrix = csr_matrix(
        (data, (row_ind, col_ind)), shape=(num_nodes, n_elements)
    )
    return connectivity_matrix


def _get_node_centered_data(
    node_coordinates: np.ndarray,
    element_table: np.ndarray,
    element_coordinates: np.ndarray,
    data: np.ndarray,
    extrapolate: bool = True,
    conforming: list[NDArray[np.int64]] | None = None,
) -> np.ndarray:
    """Node values from Element values, by the pseudo-Laplacian weights.

    Holmes & Connell (1989), AIAA 89-1932, as ported from DHI.Mesh
    `MeshNodeInterpolation`. Where three or more Elements
    surround a Node, the weights give the value at the Node of the plane that
    best fits, by least squares, the Element values at the Element centres.
    Without `extrapolate` the weights are limited to 0-2. With fewer than three
    Elements, or weights summing to zero, it is an inverse-distance average.
    A Node that belongs to no Element gets 0, with a warning.

    With Hanging nodes, `conforming` gives every Element around a Hanging
    node, so each Element is used whole, with its own center.
    """
    n_nodes = node_coordinates.shape[0]
    table = element_table if conforming is None else conforming
    pairs = _create_node_element_matrix(table, n_nodes).tocoo()
    node, elem = pairs.row, pairs.col

    def per_node(v: np.ndarray) -> np.ndarray:
        return np.bincount(node, weights=v, minlength=n_nodes)

    dx = element_coordinates[elem, 0] - node_coordinates[node, 0]
    dy = element_coordinates[elem, 1] - node_coordinates[node, 1]
    n_elements = np.bincount(node, minlength=n_nodes)
    Ixx, Iyy, Ixy = per_node(dx * dx), per_node(dy * dy), per_node(dx * dy)
    Rx, Ry = per_node(dx), per_node(dy)

    lamb = Ixx * Iyy - Ixy**2
    plane = (n_elements >= 3) & (lamb > 1e-10 * (Ixx * Iyy))
    with np.errstate(divide="ignore", invalid="ignore"):
        lambda_x = np.where(plane, (Ixy * Ry - Iyy * Rx) / lamb, 0.0)
        lambda_y = np.where(plane, (Ixy * Rx - Ixx * Ry) / lamb, 0.0)
    omega = 1.0 + lambda_x[node] * dx + lambda_y[node] * dy
    if not extrapolate:
        omega = omega.clip(0.0, 2.0)
    omega = np.where(plane[node], omega, 0.0)

    use_inverse_distance = per_node(omega) <= 1e-10
    with np.errstate(divide="ignore", invalid="ignore"):
        omega = np.where(use_inverse_distance[node], 1 / np.hypot(dx, dy), omega)
        node_values = per_node(omega * data[elem]) / per_node(omega)

    no_elements = n_elements == 0
    if no_elements.any():
        warnings.warn(
            f"{no_elements.sum()} Node(s) belong to no Element; their value is 0",
            UserWarning,
            stacklevel=3,
        )
        node_values[no_elements] = 0.0
    return node_values


def _create_tri_only_element_table(element_table: np.ndarray) -> np.ndarray:
    """Split each quad into two triangles, for a triangulation."""
    if _is_tri_only(element_table):
        return np.stack(element_table)  # type: ignore
    tris = [e for e in element_table if len(e) == 3]
    quads = np.stack([e for e in element_table if len(e) == 4])
    return np.vstack([*tris, quads[:, [0, 1, 2]], quads[:, [2, 3, 0]]])


def _cbar_extend(
    calc_data: np.ndarray | None, vmin: float | None, vmax: float | None
) -> str:
    if calc_data is None:
        return "neither"
    extend_min = calc_data.min() < vmin if vmin is not None else False
    extend_max = calc_data.max() > vmax if vmax is not None else False
    if extend_min and extend_max:
        extend = "both"
    elif extend_min:
        extend = "min"
    elif extend_max:
        extend = "max"
    else:
        extend = "neither"
    return extend


def _plot_vertical_profile(
    node_coordinates: np.ndarray,
    element_table: np.ndarray,
    values: np.ndarray,
    zn: np.ndarray | None = None,
    is_geo: bool = False,
    vmin: float | None = None,
    vmax: float | None = None,
    label: str = "",
    add_colorbar: bool = True,
    title: str | None = None,
    cmap: str | Colormap | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] | None = None,
    edge_color: str | None = None,
    **kwargs: Any,
) -> Axes:
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    nc = node_coordinates
    s_coordinate = relative_cumulative_distance(nc, is_geo=is_geo)
    z_coordinate = nc[:, 2] if zn is None else zn

    elements = _Get_2DVertical_elements(element_table)

    # plot in existing or new axes?
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    sz = np.c_[s_coordinate, z_coordinate]
    verts = sz[elements]

    if cmap is None:
        cmap = "jet"
    for removed in ("cmin", "cmax"):
        if removed in kwargs:
            raise TypeError(f"unexpected keyword argument {removed!r}")
    if edge_color is not None:
        kwargs.setdefault("edgecolor", edge_color)
    if "edgecolor" in kwargs and "edgecolors" in kwargs:
        kwargs.pop("edgecolor")
    pc = PolyCollection(verts, cmap=cmap, **kwargs)

    if vmin is None:
        vmin = np.nanmin(values)
    if vmax is None:
        vmax = np.nanmax(values)
    pc.set_clim(vmin, vmax)

    if add_colorbar:
        ax.figure.colorbar(pc, ax=ax, label=label, orientation="vertical")
    pc.set_array(values)

    ax.add_collection(pc)
    ax.autoscale()
    ax.set_xlabel("relative distance [m]")
    ax.set_ylabel("z [m]")

    if title is not None:
        ax.set_title(title)

    return ax


def _Get_2DVertical_elements(element_table: np.ndarray) -> np.ndarray:
    # if (type == DfsuFileType.DfsuVerticalProfileSigmaZ) or (
    #     type == DfsuFileType.DfsuVerticalProfileSigma
    # ):
    elements = [list(element_table[i]) for i in range(len(list(element_table)))]
    return np.asarray(elements)
