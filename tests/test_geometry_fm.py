import numpy as np
import pytest

import mikeio
from mikeio.exceptions import OutsideModelDomainError
from mikeio.spatial import (
    GeometryFM2D,
    GeometryFM3D,
    GeometryFMVerticalColumn,
    GeometryPoint2D,
)


@pytest.fixture
def simple_3d_geom() -> GeometryFM3D:
    #     x     y    z
    nc = [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 0.0, -1.0),
        (1.0, 0.0, -1.0),
        (1.0, 1.0, -1.0),
        (0.0, 0.0, -2.0),
        (1.0, 0.0, -2.0),
        (1.0, 1.0, -2.0),
    ]

    el = [(0, 1, 2, 3, 4, 5), (3, 4, 5, 6, 7, 8)]

    g = GeometryFM3D(
        node_coordinates=nc,
        element_table=el,
        projection="LONG/LAT",
        n_layers=2,
        n_sigma=2,
    )

    return g


def test_isel_list_of_indices(simple_3d_geom: GeometryFM3D) -> None:
    g = simple_3d_geom

    g1 = g.isel([0, 1])
    assert isinstance(g1, GeometryFMVerticalColumn)
    assert g1.n_layers == 2
    assert g1.element_coordinates[0, 0] == pytest.approx(0.6666666666666666)

    # you can get elements in arbitrary order
    g2 = g.isel([1, 0])
    assert isinstance(g2, GeometryFMVerticalColumn)
    assert g2.n_layers == 2
    assert g2.element_coordinates[1, 0] == pytest.approx(0.6666666666666666)


def test_isel_across_columns_is_not_a_column() -> None:
    g = mikeio.Dfsu3D("tests/testdata/oresund_sigma_z.dfsu").geometry
    t = g.top_elements
    # as many distinct layers as elements, which once passed for a single column
    assert isinstance(g.isel([t[0], t[1] - 1]), GeometryFM3D)


@pytest.fixture
def triangle_2d_geom() -> GeometryFM2D:
    #     x     y    z
    nc = [
        (0.0, 0.0, 0.0),  # 0
        (1.0, 0.0, 0.0),  # 1
        (0.5, 1.0, 0.0),  # 2
    ]

    el = [(0, 1, 2)]

    return GeometryFM2D(nc, el)


def test_single_triangle_reports_expected_counts_and_properties(
    triangle_2d_geom: GeometryFM2D,
) -> None:
    """A GeometryFM2D built from one triangle reports real counts and properties."""
    assert triangle_2d_geom.n_elements == 1
    assert triangle_2d_geom.n_nodes == 3
    assert triangle_2d_geom.is_geo
    assert triangle_2d_geom.is_tri_only
    assert triangle_2d_geom.projection == "LONG/LAT"
    assert not triangle_2d_geom.is_layered


def test_find_index_returns_element_containing_query_point(
    triangle_2d_geom: GeometryFM2D,
) -> None:
    """A point inside the triangle resolves to the element that contains it."""
    assert 0 in triangle_2d_geom.find_index(0.5, 0.5)


def test_find_index_raises_for_point_outside_domain(
    triangle_2d_geom: GeometryFM2D,
) -> None:
    """A point far outside the domain raises ValueError rather than returning a match."""
    with pytest.raises(ValueError):
        triangle_2d_geom.find_index(50.0, -50.0)


def test_find_index_gives_one_element_per_point_in_a_mesh_of_one_element(
    triangle_2d_geom: GeometryFM2D,
) -> None:
    idx = triangle_2d_geom.find_index(coords=[(0.5, 0.1), (0.5, 0.5), (0.4, 0.6)])

    assert idx.tolist() == [0, 0, 0]


def test_find_index_in_the_tip_of_a_thin_triangle() -> None:
    r"""The Elements with the 10 nearest centres can all miss the point (#1133).

    2 by 5 cells, each 5 wide and 1 tall, numbered row by row from the
    bottom left. Cell i is split along d-b into Elements 2i and 2i + 1:

        d-------------------c
        |'''---...   2i + 1 |
        |   2i    '''---... |
        a-------------------b

    The point (4.8, 2.02) is in the sharp tip of Element 8 (cell 4, a at
    (0, 2), b at (5, 2)), below d-b, which is at y = 2.04 there.
    """
    nx, ny = 2, 5
    x, y = np.meshgrid(5.0 * np.arange(nx + 1), np.arange(ny + 1.0))
    nc = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    el = []
    for k in range(ny):
        for i in range(nx):
            a, b = k * (nx + 1) + i, k * (nx + 1) + i + 1
            c, d = b + nx + 1, a + nx + 1
            el += [(a, b, d), (b, c, d)]
    g = GeometryFM2D(nc, el, projection="NON-UTM")

    assert g.find_index(coords=[(4.8, 2.02)]).tolist() == [8]


def test_repr_reports_node_count(triangle_2d_geom: GeometryFM2D) -> None:
    """The repr summarizes the geometry, including its node count."""
    assert "nodes: 3" in repr(triangle_2d_geom)


def test_too_many_elements() -> None:
    #     x     y    z
    nc = [
        (0.0, 0.0, 0.0),  # 0
        (1.0, 0.0, 0.0),  # 1
        (0.5, 1.0, 0.0),  # 2
    ]

    el = [(0, 1, 2, 3)]  # There is no node #3

    with pytest.raises(ValueError) as excinfo:
        GeometryFM2D(nc, el)

    assert "element" in str(excinfo.value).lower()


def test_overset_grid() -> None:
    #     x     y    z
    nc = [
        (0.0, 0.0, 0.0),  # 0
        (1.0, 0.0, 0.0),  # 1
        (0.5, 1.0, 0.0),  # 2
    ]

    el = [(0, 1, 2)]

    proj = "UTM-33"
    g = GeometryFM2D(nc, el, projection=proj)
    grid = g.get_overset_grid(dx=0.5)
    assert grid.nx == 2
    assert grid.ny == 2
    assert grid.projection_string == proj


def test_area() -> None:
    #     x     y    z
    nc = [
        (0.0, 0.0, 0.0),  # 0
        (1.0, 0.0, 0.0),  # 1
        (1.0, 1.0, 0.0),  # 2
        (0.0, 1.0, 0.0),  # 3
    ]

    el = [(0, 1, 2, 3)]

    g = GeometryFM2D(node_coordinates=nc, element_table=el, projection="LONG/LAT")
    assert not g.is_tri_only
    area = g.get_element_area()
    assert len(area) == g.n_elements
    assert area > 0.0


def test_find_index_simple_domain() -> None:
    #     x     y    z
    nc = [
        (0.0, 0.0, 0.0),  # 0
        (1.0, 0.0, 0.0),  # 1
        (1.0, 1.0, 0.0),  # 2
        (0.0, 1.0, 0.0),  # 3
        (0.5, 1.5, 0.0),  # 4
    ]

    el = [(0, 1, 2), (0, 2, 3), (3, 2, 4)]

    g = GeometryFM2D(node_coordinates=nc, element_table=el, projection="LONG/LAT")
    idx = g.find_index(0.5, 0.1)
    assert 0 in idx

    # look for multiple points in the same call
    idx = g.find_index(coords=[(0.5, 0.1), (0.1, 0.5)])

    # TODO checking for subsets can only be done if this is a set
    # assert {0, 1} <= idx
    assert 0 in idx
    assert 1 in idx

    # look for the same points multiple times
    idx = g.find_index(coords=[(0.5, 0.1), (0.5, 0.1)])

    # the current behavior is to return the same index twice
    # but this could be changed to return only unique indices
    assert len(idx) == 2
    assert 0 in idx

    with pytest.raises(OutsideModelDomainError) as ex:
        g.find_index(-0.5, -0.1)

    assert ex.value.x == -0.5
    assert ex.value.y == -0.1
    assert 0 in ex.value.indices


def test_isel_simple_domain() -> None:
    #     x     y    z
    nc = [
        (0.0, 0.0, 0.0),  # 0
        (1.0, 0.0, 0.0),  # 1
        (1.0, 1.0, 0.0),  # 2
        (0.0, 1.0, 0.0),  # 3
        (0.5, 1.5, 0.0),  # 4
    ]

    el = [(0, 1, 2), (0, 2, 3), (3, 2, 4)]

    g = GeometryFM2D(node_coordinates=nc, element_table=el, projection="LONG/LAT")
    gp = g.isel(0)
    assert isinstance(gp, GeometryPoint2D)
    assert gp.projection == g.projection


def test_isel_list_of_indices_simple_domain() -> None:
    #     x     y    z
    nc = [
        (0.0, 0.0, 0.0),  # 0
        (1.0, 0.0, 0.0),  # 1
        (1.0, 1.0, 0.0),  # 2
        (0.0, 1.0, 0.0),  # 3
        (0.5, 1.5, 0.0),  # 4
    ]

    el = [(0, 1, 2), (0, 2, 3), (3, 2, 4)]

    g = GeometryFM2D(node_coordinates=nc, element_table=el, projection="LONG/LAT")
    g1 = g.isel([0, 1])
    assert isinstance(g1, GeometryFM2D)
    assert g1.element_coordinates[0, 0] == pytest.approx(0.6666666666666666)

    g2 = g.isel([1, 0])
    assert isinstance(g2, GeometryFM2D)
    assert g2.element_coordinates[1, 0] == pytest.approx(0.6666666666666666)


def test_plot_mesh() -> None:
    #     x     y    z
    nc = [
        (0.0, 0.0, 0.0),  # 0
        (1.0, 0.0, 0.0),  # 1
        (1.0, 1.0, 0.0),  # 2
        (0.0, 1.0, 0.0),  # 3
    ]

    el = [(0, 1, 2), (0, 2, 3)]

    g = GeometryFM2D(node_coordinates=nc, element_table=el, projection="LONG/LAT")
    assert g.n_elements == 2
    g.plot.mesh()


def test_layered(simple_3d_geom: GeometryFM3D) -> None:
    g = simple_3d_geom

    assert g.n_elements == 2
    assert g.n_layers == 2

    assert len(g.top_elements) == 1

    # find vertical column
    idx = g.find_index(x=0.9, y=0.1)
    assert len(idx) == 2

    # subset
    g2 = g.isel(idx)
    assert isinstance(g2, GeometryFMVerticalColumn)
    assert g2.n_layers == 2
    assert g2.n_elements == 2

    assert "elements: 2" in repr(g2)
    assert "layers: 2" in repr(g2)


def test_equality() -> None:
    nc = [
        (0.0, 0.0, 0.0),  # 0
        (1.0, 0.0, 0.0),  # 1
        (1.0, 1.0, 0.0),  # 2
        (0.0, 1.0, 0.0),  # 3
    ]

    el = [(0, 1, 2), (0, 2, 3)]

    g = GeometryFM2D(node_coordinates=nc, element_table=el, projection="LONG/LAT")
    g2 = GeometryFM2D(node_coordinates=nc, element_table=el, projection="LONG/LAT")

    assert g == g2

    g3 = GeometryFM2D(node_coordinates=nc, element_table=el, projection="UTM-33")
    assert g != g3


def test_equality_shifted_coords() -> None:
    nc1 = [
        (0.0, 0.0, 0.0),  # 0
        (1.0, 0.0, 0.0),  # 1
        (1.0, 1.0, 0.0),  # 2
        (0.0, 1.0, 0.0),  # 3
    ]

    el = [(0, 1, 2), (0, 2, 3)]
    g = GeometryFM2D(node_coordinates=nc1, element_table=el, projection="LONG/LAT")

    nc2 = [
        (0.1, 0.0, 0.0),  # 0
        (1.0, 0.0, 0.0),  # 1
        (1.0, 1.0, 0.0),  # 2
        (0.1, 1.0, 0.0),  # 3
    ]

    g2 = GeometryFM2D(node_coordinates=nc2, element_table=el, projection="LONG/LAT")
    assert g != g2


def test_contains_with_pinched_boundary_node() -> None:
    # 3x3 squares split into triangles, squares (0,0) and (1,1) removed:
    # the two holes touch in node (1,1), shared by four boundary faces
    xy = [(3, 3), (2, 3), (1, 3), (0, 3), (3, 2), (2, 2), (1, 2), (0, 2)]
    xy += [(3, 1), (2, 1), (1, 1), (0, 1), (3, 0), (2, 0), (1, 0)]
    nodes = np.array([(x, y, 0.0) for x, y in xy])
    elements = np.array(
        [[14, 13, 9], [14, 9, 10], [13, 12, 8], [13, 8, 9], [11, 10, 6]]
        + [[11, 6, 7], [9, 8, 4], [9, 4, 5], [7, 6, 2], [7, 2, 3]]
        + [[6, 5, 1], [6, 1, 2], [5, 4, 0], [5, 0, 1]]
    )
    pts = np.array([(0.5, 0.5), (1.5, 1.5), (0.5, 1.5), (2.7, 0.3), (2.7, 1.3)])
    expected = [False, False, True, True, True]

    g = GeometryFM2D(
        node_coordinates=nodes, element_table=elements, projection="NON-UTM"
    )
    assert g.contains(pts).tolist() == expected

    # independent of the node numbering
    g2 = GeometryFM2D(
        node_coordinates=nodes[::-1], element_table=14 - elements, projection="NON-UTM"
    )
    assert g2.contains(pts).tolist() == expected
