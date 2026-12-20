from pathlib import Path
from datetime import datetime
from typing import Any
import numpy as np
import pandas as pd
import pytest

import mikeio
from mikeio import EUMType, ItemInfo, Dataset
from mikeio.exceptions import OutsideModelDomainError


@pytest.fixture
def ds1() -> Dataset:
    nt = 10
    ne = 7

    d1 = np.zeros([nt, ne]) + 0.1
    d2 = np.zeros([nt, ne]) + 0.2
    data = [d1, d2]

    time = pd.date_range(start=datetime(2000, 1, 1), freq="s", periods=nt)
    items = [ItemInfo("Foo"), ItemInfo("Bar")]
    return mikeio.Dataset.from_numpy(
        data=data, time=time, items=items, geometry=mikeio.Grid1D(nx=7, dx=1)
    )


@pytest.fixture
def ds2() -> Dataset:
    nt = 10
    ne = 7

    d1 = np.zeros([nt, ne]) + 1.0
    d2 = np.zeros([nt, ne]) + 2.0
    data = [d1, d2]

    time = pd.date_range(start=datetime(2000, 1, 1), freq="s", periods=nt)
    items = [ItemInfo("Foo"), ItemInfo("Bar")]
    return mikeio.Dataset.from_numpy(data=data, time=time, items=items)


@pytest.fixture
def ds3() -> Dataset:
    nt = 100
    d1 = np.zeros([nt, 100, 30]) + 1.5
    d2 = np.zeros([nt, 100, 30]) + 2.0
    d3 = np.zeros([nt, 100, 30]) + 3.0

    data = [d1, d2, d3]

    time = pd.date_range("2000-1-2", freq="h", periods=nt)
    items = [ItemInfo(x) for x in ["Foo", "Bar", "Baz"]]
    return mikeio.Dataset.from_numpy(data=data, time=time, items=items)


def test_get_names() -> None:
    nt = 100
    d = np.zeros([nt, 100, 30]) + 1.0
    time = pd.date_range(start=datetime(2000, 1, 1), freq="s", periods=nt)
    data_vars = {"Foo": mikeio.DataArray(data=d, time=time, item=ItemInfo(name="Foo"))}

    ds = mikeio.Dataset(data_vars)

    assert ds["Foo"].name == "Foo"
    assert ds["Foo"].type == EUMType.Undefined
    assert repr(ds["Foo"].unit) == "undefined"
    assert ds.names == ["Foo"]


def test_properties(ds1: Dataset) -> None:
    nt = 10
    ne = 7
    time = pd.date_range(start=datetime(2000, 1, 1), freq="s", periods=nt)

    assert ds1.names == ["Foo", "Bar"]
    assert ds1.n_items == 2

    assert np.all(ds1.time == time)
    assert ds1.n_timesteps == nt
    assert ds1.timestep == 1
    assert ds1.start_time == time[0]
    assert ds1.end_time == time[-1]

    assert ds1.shape == (nt, ne)
    assert ds1.dims == ("time", "x")
    assert ds1.geometry.nx == 7
    with pytest.raises(AttributeError, match="has no z-coordinates"):
        _ = ds1.z.nodes

    assert isinstance(ds1.items[0], ItemInfo)


def test_contains_checks_item_names(ds1: Dataset) -> None:
    assert "Foo" in ds1
    assert "Nonexistent" not in ds1
    assert 0 not in ds1  # an item number is not a name
    assert ds1["Foo"] not in ds1  # nor is a DataArray


def test_setitem_by_name_does_not_rename_source(ds1: Dataset) -> None:
    ds1["Copy"] = ds1["Foo"]

    assert ds1.names == ["Foo", "Bar", "Copy"]
    assert ds1["Foo"].name == "Foo"
    assert ds1["Copy"].name == "Copy"
    assert ds1["Copy"] is not ds1["Foo"]
    np.testing.assert_array_equal(ds1["Copy"].to_numpy(), ds1["Foo"].to_numpy())


def test_setitem_by_name_replaces_in_place_of_existing_item(ds1: Dataset) -> None:
    ds1["Foo"] = ds1["Foo"] + 1.0

    assert ds1.names == ["Foo", "Bar"]  # item numbers unchanged
    assert ds1["Foo"].to_numpy()[0, 0] == pytest.approx(1.1)


def test_setitem_by_position_keeps_the_name_at_that_position(ds1: Dataset) -> None:
    bar = ds1["Bar"]
    with pytest.warns(FutureWarning, match=r'ds\["Foo"\] = '):
        ds1[0] = bar  # type: ignore[deprecated]

    assert ds1.names == ["Foo", "Bar"]
    assert ds1["Foo"].name == "Foo"
    assert ds1["Foo"].to_numpy()[0, 0] == pytest.approx(0.2)
    assert bar.name == "Bar"


def test_constructor_from_mapping_does_not_rename_source(ds1: Dataset) -> None:
    foo = ds1["Foo"]
    ds = mikeio.Dataset({"Renamed": foo})

    assert ds.names == ["Renamed"]
    assert foo.name == "Foo"


def test_insert(ds1: Dataset) -> None:
    da = ds1["Foo"].copy()
    da.name = "Baz"

    with pytest.warns(FutureWarning, match=r"mikeio.Dataset\(\[\*ds, da\]\)"):
        ds1.insert(1, da)  # type: ignore[deprecated]
    assert ds1.names == ["Foo", "Baz", "Bar"]


def test_insert_bad_index(ds1: Dataset) -> None:
    da = ds1["Foo"].copy()
    da.name = "Baz"
    with pytest.warns(FutureWarning), pytest.raises(IndexError):
        ds1[2] = da  # type: ignore[deprecated]

    # inserting at high index is consistent list.insert
    with pytest.warns(FutureWarning):
        ds1.insert(999, da)  # type: ignore[deprecated]
    assert len(ds1) == 3


def test_insert_replacement_sets_order_by_selection(ds1: Dataset) -> None:
    da = ds1["Foo"].copy()
    da.name = "Baz"

    ds = mikeio.Dataset([*ds1, da])[["Foo", "Baz", "Bar"]]

    assert ds.names == ["Foo", "Baz", "Bar"]


def test_remove(ds1: Dataset) -> None:
    ds2 = ds1.copy()
    with pytest.warns(FutureWarning, match=r'ds\[\["a", "b"\]\]'):
        ds1.remove(-1)  # type: ignore[deprecated]
    assert ds1.names == ["Foo"]

    with pytest.warns(FutureWarning), pytest.raises(KeyError):
        ds1.remove("Bar")  # type: ignore[deprecated]

    with pytest.warns(FutureWarning, match=r"del ds\[\.\.\.\]"):
        del ds2["Foo"]  # type: ignore[deprecated]
    assert ds2.names == ["Bar"]


def test_remove_replacement_selects_items_to_keep(ds1: Dataset) -> None:
    assert ds1[["Foo"]].names == ["Foo"]
    assert ds1.names == ["Foo", "Bar"]


def test_item_attribute_access_is_deprecated() -> None:
    time = pd.date_range(start=datetime(2000, 1, 1), freq="s", periods=3)
    ds = mikeio.Dataset(
        [mikeio.DataArray(name="Surface elevation", data=np.ones(3), time=time)]
    )

    with pytest.warns(
        FutureWarning, match=r'Use ds\["Surface elevation"\] instead'
    ) as w:
        da = ds.Surface_elevation  # type: ignore[attr-defined]

    assert da is ds["Surface elevation"]
    assert w[0].filename == __file__  # attributed to the caller, not MIKE IO


def test_item_attribute_access_exact_name_wins() -> None:
    time = pd.date_range(start=datetime(2000, 1, 1), freq="s", periods=3)
    ds = mikeio.Dataset([mikeio.DataArray(name="Foo", data=np.ones(3), time=time)])

    with pytest.warns(FutureWarning, match=r'ds\["Foo"\]'):
        assert ds.Foo is ds["Foo"]  # type: ignore[attr-defined]


def test_item_attribute_access_ambiguous_safe_name_raises() -> None:
    time = pd.date_range(start=datetime(2000, 1, 1), freq="s", periods=3)
    ds = mikeio.Dataset(
        [
            mikeio.DataArray(name="U velocity", data=np.ones(3), time=time),
            mikeio.DataArray(name="U-velocity", data=np.ones(3), time=time),
        ]
    )

    with pytest.raises(AttributeError, match="could be any of"):
        ds.U_velocity  # type: ignore[attr-defined]


def test_unknown_attribute_error_points_to_names(ds1: Dataset) -> None:
    with pytest.raises(AttributeError, match=r"ds.names"):
        ds1.Fooo  # type: ignore[attr-defined]
    assert not hasattr(ds1, "Fooo")


@pytest.mark.parametrize(
    "name, hint",
    [
        ("keys", "ds.names"),
        ("data_vars", "ds.names"),
        ("columns", "ds.names"),
        ("variables", "ds.names"),
        ("values", r"ds.to_numpy\(\)"),
        ("drop", r'ds\[\["a", "b"\]\]'),
        ("drop_vars", r'ds\[\["a", "b"\]\]'),
    ],
)
def test_attributes_from_other_libraries_raise_with_hint(
    ds1: Dataset, name: str, hint: str
) -> None:
    with pytest.raises(AttributeError, match=hint):
        getattr(ds1, name)


def test_item_named_like_foreign_attribute_is_not_reachable_as_attribute() -> None:
    time = pd.date_range(start=datetime(2000, 1, 1), freq="s", periods=3)
    ds = mikeio.Dataset([mikeio.DataArray(name="values", data=np.ones(3), time=time)])

    with pytest.raises(AttributeError, match=r"to_numpy"):
        ds.values  # type: ignore[attr-defined]
    assert ds["values"].name == "values"


def test_dataset_pickles_and_copies(ds1: Dataset) -> None:
    import copy
    import pickle

    for ds in (pickle.loads(pickle.dumps(ds1)), copy.deepcopy(ds1), copy.copy(ds1)):
        assert ds.names == ["Foo", "Bar"]
        assert ds["Foo"].to_numpy()[0, 0] == ds1["Foo"].to_numpy()[0, 0]


def test_item_named_like_reserved_property(tmp_path: Path) -> None:
    # An item whose safe-name matches a read-only Dataset property (e.g. the
    # z-coordinate accessor) must not crash construction by shadowing it.
    # Regression for the read-only `z` property added in #977: dfs0 files can
    # carry a vertical-coordinate item literally named "z".
    time = pd.date_range(start=datetime(2000, 1, 1), freq="s", periods=3)
    da_z = mikeio.DataArray(name="z", data=np.zeros(3), time=time)
    da_foo = mikeio.DataArray(name="Foo", data=np.ones(3), time=time)

    ds = mikeio.Dataset([da_z, da_foo])

    # item is reachable via indexing
    assert ds["z"].name == "z"
    # the reserved attribute still resolves to the z-accessor, not the item
    assert ds.z is not ds["z"]

    # survives a dfs0 round-trip (the exact modelskill failure path)
    fp = tmp_path / "z_item.dfs0"
    ds.to_dfs(fp)
    ds2 = mikeio.read(fp)
    assert ds2["z"].name == "z"


def test_item_named_like_reserved_method() -> None:
    # An item whose safe-name matches a Dataset method (e.g. "mean") must not
    # shadow the method on the instance; the method stays callable and the item
    # is reachable via indexing.
    time = pd.date_range(start=datetime(2000, 1, 1), freq="s", periods=3)
    da_mean = mikeio.DataArray(name="mean", data=np.arange(3.0), time=time)

    ds = mikeio.Dataset([da_mean])

    assert ds["mean"].name == "mean"
    # ds.mean is the aggregation method, not the item
    reduced = ds.mean(axis="time")
    assert isinstance(reduced, Dataset)


def test_item_named_like_instance_attr() -> None:
    # The collision guard must also cover instance attributes set in __init__
    # (plot, title, _data_vars), not just class members — an item named "plot"
    # would otherwise clobber the DatasetPlotter and break ds.plot.scatter(...).
    time = pd.date_range(start=datetime(2000, 1, 1), freq="s", periods=3)
    da = mikeio.DataArray(name="Foo", data=np.ones(3), time=time)

    ds = mikeio.Dataset([da])
    # add an item named "plot" after construction
    ds["plot"] = mikeio.DataArray(name="plot", data=np.zeros(3), time=time)

    # the item is reachable via indexing
    assert ds["plot"].name == "plot"
    # ds.plot is still the plotter, not the item
    assert ds.plot is not ds["plot"]


def test_aggregate_over_items_produces_method_named_item() -> None:
    # aggregate(axis="items") names the result after the aggregation function
    # ("nanmean"), which collides with Dataset.nanmean. This is the documented
    # operation the ADR cites as the reason the collision skip is silent.
    time = pd.date_range(start=datetime(2000, 1, 1), freq="s", periods=3)
    ds = mikeio.Dataset(
        [
            mikeio.DataArray(name="A", data=np.ones(3), time=time),
            mikeio.DataArray(name="B", data=np.zeros(3), time=time),
        ]
    )

    agg = ds.aggregate(axis="items")

    assert "nanmean" in agg.names
    assert agg["nanmean"].name == "nanmean"  # item reachable by key
    assert callable(agg.nanmean)  # method not shadowed by the item


def test_rename_item_into_reserved_name() -> None:
    # Renaming an item to a method-like name must not shadow the method.
    time = pd.date_range(start=datetime(2000, 1, 1), freq="s", periods=3)
    ds = mikeio.Dataset([mikeio.DataArray(name="Foo", data=np.ones(3), time=time)])

    ds2 = ds.rename({"Foo": "mean"})

    assert ds2["mean"].name == "mean"  # item reachable by key
    assert callable(ds2.mean)  # method not shadowed by the renamed item


def test_init_instance_attrs_are_collision_protected() -> None:
    # Every attribute __init__ sets on the instance (plot, title, ...) must win
    # over an item of the same name.
    time = pd.date_range(start=datetime(2000, 1, 1), freq="s", periods=3)
    base = mikeio.Dataset([mikeio.DataArray(name="Foo", data=np.ones(3), time=time)])
    # instance attributes that are not the item dict and not items themselves
    instance_attrs = set(vars(base)) - set(base.names) - {"_data_vars"}
    assert instance_attrs  # sanity: there is something to protect (plot, title)

    for attr in instance_attrs:
        original_type = type(getattr(base, attr))
        ds = mikeio.Dataset([mikeio.DataArray(name="Foo", data=np.ones(3), time=time)])
        ds[attr] = mikeio.DataArray(name=attr, data=np.zeros(3), time=time)
        # the real instance attribute is preserved, not replaced by the item
        assert type(getattr(ds, attr)) is original_type
        # and the item is still reachable by key
        assert ds[attr].name == attr


def test_getitem_time_string_not_supported(ds3: Dataset) -> None:
    # time = pd.date_range("2000-1-2", freq="h", periods=100)

    # string indexing is not supported, use .sel(time=...) or .isel(time=...) instead
    with pytest.raises(KeyError):
        ds3["2000-1-2"]  # type: ignore

    with pytest.raises(TypeError):
        ds3["2000-1-2":"2000-1-3 00:00"]  # type: ignore

    time = ["2000-1-2 04:00:00", "2000-1-2 08:00:00", "2000-1-2 12:00:00"]
    with pytest.raises(KeyError):
        ds3[time]  # type: ignore


def test_select_subset_isel() -> None:
    nt = 100
    d1 = np.zeros([nt, 100, 30]) + 1.5
    d2 = np.zeros([nt, 100, 30]) + 2.0

    d1[0, 10, :] = 2.0
    d2[0, 10, :] = 3.0

    time = pd.date_range(start=datetime(2000, 1, 1), freq="s", periods=nt)

    geometry = mikeio.Grid2D(nx=30, ny=100, bbox=[0, 0, 1, 1])

    data = {
        "Foo": mikeio.DataArray(
            data=d1, time=time, geometry=geometry, item=ItemInfo("Foo")
        ),
        "Bar": mikeio.DataArray(
            data=d2, time=time, geometry=geometry, item=ItemInfo("Bar")
        ),
    }

    ds = mikeio.Dataset(data)

    selds = ds.isel(y=10)

    assert len(selds.items) == 2
    assert len(selds.to_numpy()) == 2
    assert selds["Foo"].shape == (100, 30)
    assert selds["Foo"].to_numpy()[0, 0] == 2.0
    assert selds["Bar"].to_numpy()[0, 0] == 3.0


def test_select_subset_isel_axis_out_of_range_error(ds2: Dataset) -> None:
    assert len(ds2.shape) == 2
    dss = ds2.isel(idx=0)

    # After subsetting there is only one dimension
    assert "y" not in dss.dims

    with pytest.raises(ValueError):
        dss.isel(y=0)


def test_isel_named_axis(ds2: mikeio.Dataset) -> None:
    dss = ds2.isel(time=0)
    assert len(dss.shape) == 1


def test_select_temporal_subset_by_idx() -> None:
    nt = 100
    d1 = np.zeros([nt, 100, 30]) + 1.5
    d2 = np.zeros([nt, 100, 30]) + 2.0

    d1[0, 10, :] = 2.0
    d2[0, 10, :] = 3.0
    data = [d1, d2]

    time = pd.date_range(start=datetime(2000, 1, 1), freq="s", periods=nt)
    items = [ItemInfo("Foo"), ItemInfo("Bar")]
    ds = mikeio.Dataset.from_numpy(data=data, time=time, items=items)

    selds = ds.isel(time=[0, 1, 2])

    assert len(selds) == 2
    assert selds["Foo"].shape == (3, 100, 30)


def test_isel_time_every_other_timestep() -> None:
    nt = 10
    time = pd.date_range(start=datetime(2000, 1, 1), freq="h", periods=nt)
    ds = mikeio.Dataset.from_numpy(
        data=[np.arange(nt, dtype=float)], time=time, items=[ItemInfo("Foo")]
    )

    assert ds.isel(time=range(0, nt, 2)).n_timesteps == 5
    assert ds.isel(time=slice(None, None, 2)).n_timesteps == 5


def test_temporal_subset_fancy_string_not_supported() -> None:
    # string indexing is not supported, use .sel(time=...) instead
    nt = (24 * 31) + 1
    d1 = np.zeros([nt, 100, 30]) + 1.5
    d2 = np.zeros([nt, 100, 30]) + 2.0
    data = [d1, d2]

    time = pd.date_range("2000-1-1", freq="h", periods=nt)
    items = [ItemInfo("Foo"), ItemInfo("Bar")]
    ds = mikeio.Dataset.from_numpy(data=data, time=time, items=items)

    assert ds.time[0].hour == 0
    assert ds.time[-1].hour == 0

    with pytest.raises(TypeError):
        ds["2000-01-01 00:00":"2000-01-02 00:00"]  # type: ignore

    with pytest.raises(TypeError):
        ds[:"2000-01-02 00:00"]  # type: ignore

    with pytest.raises(TypeError):
        ds["2000-01-31 00:00":]  # type: ignore

    with pytest.raises(TypeError):
        ds["2000-01-30":]  # type: ignore


def test_select_item_by_name() -> None:
    nt = 100
    d1 = np.zeros([nt, 100, 30]) + 1.5
    d2 = np.zeros([nt, 100, 30]) + 2.0

    d1[0, 10, :] = 2.0
    d2[0, 10, :] = 3.0
    data = [d1, d2]

    time = pd.date_range("2000-1-2", freq="h", periods=nt)
    items = [ItemInfo("Foo"), ItemInfo("Bar")]
    ds = mikeio.Dataset.from_numpy(data=data, time=time, items=items)

    foo_data = ds["Foo"]
    assert foo_data.to_numpy()[0, 10, 0] == 2.0


def test_missing_item_error() -> None:
    nt = 100

    da1 = mikeio.DataArray(
        data=np.zeros(nt),
        time=pd.date_range("2000-1-2", freq="h", periods=nt),
        name="Foo",
    )

    da2 = mikeio.DataArray(
        data=np.ones(nt),
        time=pd.date_range("2000-1-2", freq="h", periods=nt),
        name="Bar",
    )

    ds = mikeio.Dataset([da1, da2])

    with pytest.raises(KeyError, match="Baz"):
        ds["Baz"]  # there is no Bar item


def test_select_multiple_items_by_name() -> None:
    nt = 100
    d1 = np.zeros([nt, 100, 30]) + 1.5
    d2 = np.zeros([nt, 100, 30]) + 2.0
    d3 = np.zeros([nt, 100, 30]) + 3.0

    data = [d1, d2, d3]

    time = pd.date_range("2000-1-2", freq="h", periods=nt)
    items = [ItemInfo(x) for x in ["Foo", "Bar", "Baz"]]
    ds = mikeio.Dataset.from_numpy(data=data, time=time, items=items)

    assert len(ds) == 3  # Length of a dataset is the number of items

    newds = ds[["Baz", "Foo"]]
    assert newds.items[0].name == "Baz"
    assert newds.items[1].name == "Foo"
    assert newds["Foo"].to_numpy()[0, 10, 0] == 1.5

    assert len(newds) == 2


def test_select_multiple_items_by_index(ds3: Dataset) -> None:
    assert len(ds3) == 3  # Length of a dataset is the number of items

    newds = ds3[[2, 0]]
    assert len(newds) == 2
    assert newds.items[0].name == "Baz"
    assert newds.items[1].name == "Foo"
    assert newds["Foo"].to_numpy()[0, 10, 0] == 1.5


def test_select_multiple_items_by_slice(ds3: Dataset) -> None:
    assert len(ds3) == 3  # Length of a dataset is the number of items

    with pytest.warns(FutureWarning, match=r"ds\[\[\'Foo\', \'Bar\'\]\]"):
        newds = ds3[:2]  # type: ignore[deprecated]
    assert len(newds) == 2
    assert newds.items[0].name == "Foo"
    assert newds.items[1].name == "Bar"
    assert newds["Foo"].to_numpy()[0, 10, 0] == 1.5


def test_select_subset_isel_multiple_idxs() -> None:
    nt = 100
    d1 = np.zeros([nt, 100, 30]) + 1.5
    d2 = np.zeros([nt, 100, 30]) + 2.0

    data = [d1, d2]

    time = pd.date_range("2000-1-2", freq="h", periods=nt)
    items = [ItemInfo("Foo"), ItemInfo("Bar")]
    ds = mikeio.Dataset.from_numpy(data=data, time=time, items=items)

    selds = ds.isel(y=[10, 15])

    assert len(selds.items) == 2
    assert len(selds.to_numpy()) == 2
    assert selds["Foo"].shape == (100, 2, 30)


def test_decribe(ds1: Dataset) -> None:
    df = ds1.describe()
    assert df.columns[0] == "Foo"
    assert df.Bar["mean"] == pytest.approx(0.2)
    assert df.Foo["max"] == pytest.approx(0.1)


def test_create_undefined_eum_type() -> None:
    nt = 100
    d1 = np.zeros([nt])
    d2 = np.zeros([nt])

    time = pd.date_range("2000-1-2", freq="h", periods=nt)
    data = {
        "Item 1": mikeio.DataArray(d1, time=time),
        "Item 2": mikeio.DataArray(d2, time=time),
    }

    ds = mikeio.Dataset(data)

    assert len(ds.items) == 2
    assert len(ds.to_numpy()) == 2
    assert ds[0].name == "Item 1"
    assert ds[0].type == EUMType.Undefined


def test_to_dataframe_single_timestep() -> None:
    nt = 1
    d1 = np.zeros([nt])
    d2 = np.zeros([nt])

    data = [d1, d2]

    time = pd.date_range("2000-1-2", freq="h", periods=nt)
    items = [ItemInfo("Foo"), ItemInfo("Bar")]
    ds = mikeio.Dataset.from_numpy(data=data, time=time, items=items)
    df = ds.to_dataframe()

    assert "Bar" in df.columns

    df2 = ds.to_pandas()
    assert df2.shape == (1, 2)


def test_to_dataframe() -> None:
    nt = 100
    d1 = np.zeros([nt])
    d2 = np.zeros([nt])

    data = [d1, d2]

    time = pd.date_range("2000-1-2", freq="h", periods=nt)
    items = [ItemInfo("Foo"), ItemInfo("Bar")]
    ds = mikeio.Dataset.from_numpy(data=data, time=time, items=items)
    df = ds.to_dataframe()

    assert list(df.columns) == ["Foo", "Bar"]
    assert isinstance(df.index, pd.DatetimeIndex)


def test_to_pandas_single_item_dataset() -> None:
    da = mikeio.DataArray(
        data=np.zeros(5), time=pd.date_range("2000", freq="D", periods=5), name="Foo"
    )
    ds = mikeio.Dataset([da])

    series = ds.to_pandas()

    assert series.shape == (5,)
    assert series.name == "Foo"


def test_multidimensional_to_dataframe_no_supported() -> None:
    nt = 100
    d1 = np.zeros([nt, 2])

    time = pd.date_range("2000-1-2", freq="h", periods=nt)
    items = [ItemInfo("Foo")]
    ds = mikeio.Dataset.from_numpy(data=[d1], time=time, items=items)

    with pytest.raises(ValueError):
        ds.to_dataframe()


def test_interp_time() -> None:
    nt = 4
    d = np.zeros([nt, 10, 3])
    d[1] = 2.0
    d[3] = 4.0
    data = [d]
    time = pd.date_range("2000-1-1", freq="D", periods=nt)
    items = [ItemInfo("Foo")]
    ds = mikeio.Dataset.from_numpy(data=data, time=time, items=items)

    assert ds[0].shape == (nt, 10, 3)

    dsi = ds.interp_time(dt=3600)

    assert ds.time[0] == dsi.time[0]
    assert dsi[0].shape == (73, 10, 3)

    dsi2 = ds.interp_time(freq="2h")
    assert dsi2.timestep == 2 * 3600

    with pytest.raises(ValueError, match="dt or freq"):
        ds.interp_time()

    dsi3 = ds.interp(time=pd.date_range("2000-1-1", freq="h", periods=10))
    assert dsi3.time[0] == pd.Timestamp("2000-01-01 00:00:00")
    assert dsi3.time[-1] == pd.Timestamp("2000-01-01 09:00:00")


def test_interp_time_to_other_dataset() -> None:
    nt = 4
    data = [np.zeros([nt, 10, 3])]
    time = pd.date_range("2000-1-1", freq="D", periods=nt)
    items = [ItemInfo("Foo")]
    ds1 = mikeio.Dataset.from_numpy(data=data, time=time, items=items)

    nt = 12
    data = [np.ones((nt, 10, 3))]
    time = pd.date_range("2000-1-1", freq="h", periods=nt)
    items = [ItemInfo("Foo")]
    ds2 = mikeio.Dataset.from_numpy(data=data, time=time, items=items)

    dsi = ds1.interp_time(dt=ds2.time)

    assert dsi.time[0] == ds2.time[0]
    assert dsi.time[-1] == ds2.time[-1]
    assert len(dsi.time) == len(ds2.time)
    assert dsi[0].shape[0] == ds2[0].shape[0]

    # Accept dataset as argument
    dsi2 = ds1.interp_time(ds2)
    assert dsi2.time[0] == ds2.time[0]


def test_extrapolate() -> None:
    nt = 2
    data = [np.zeros([nt, 10, 3])]
    time = pd.date_range("2000-1-1", freq="D", periods=nt)
    items = [ItemInfo("Foo")]
    ds1 = mikeio.Dataset.from_numpy(data=data, time=time, items=items)
    assert ds1.shape == (nt, 10, 3)

    ## mikeio.Dataset 2 partly overlapping with mikeio.Dataset 1
    nt = 3
    data = [np.ones([nt, 10, 3])]
    time = pd.date_range("2000-1-2", freq="h", periods=nt)
    items = [ItemInfo("Foo")]
    ds2 = mikeio.Dataset.from_numpy(data=data, time=time, items=items)

    dsi = ds1.interp_time(dt=ds2.time, fill_value=1.0)

    assert dsi.time[0] == ds2.time[0]
    assert dsi.time[-1] == ds2.time[-1]
    assert len(dsi.time) == len(ds2.time)
    assert dsi[0].values[0] == pytest.approx(0.0)
    assert dsi[0].values[1] == pytest.approx(1.0)  # filled
    assert dsi[0].values[2] == pytest.approx(1.0)  # filled


def test_extrapolate_not_allowed() -> None:
    ## mikeio.Dataset 1
    nt = 2
    data = [np.zeros([nt, 10, 3])]
    time = pd.date_range("2000-1-1", freq="D", periods=nt)
    items = [ItemInfo("Foo")]
    ds1 = mikeio.Dataset.from_numpy(data=data, time=time, items=items)
    assert ds1.shape == (nt, 10, 3)

    ## mikeio.Dataset 2 partly overlapping with mikeio.Dataset 1
    nt = 3
    data = [np.ones([nt, 10, 3])]
    time = pd.date_range("2000-1-2", freq="h", periods=nt)
    items = [ItemInfo("Foo")]
    ds2 = mikeio.Dataset.from_numpy(data=data, time=time, items=items)

    with pytest.raises(ValueError):
        ds1.interp_time(dt=ds2.time, fill_value=1.0, extrapolate=False)


def test_get_data_name() -> None:
    nt = 100
    data = [np.zeros([nt, 100, 30]) + 1.0]
    time = pd.date_range("2000-1-2", freq="h", periods=nt)
    items = [ItemInfo("Foo")]
    ds = mikeio.Dataset.from_numpy(data=data, time=time, items=items)

    assert ds["Foo"].shape == (100, 100, 30)


def test_modify_selected_variable() -> None:
    nt = 100

    time = pd.date_range("2000-1-2", freq="h", periods=nt)
    items = [ItemInfo("Foo")]
    ds = mikeio.Dataset.from_numpy([np.zeros((nt, 10))], time, items)

    assert ds["Foo"].to_numpy()[0, 0] == 0.0

    foo = ds["Foo"]
    foo_mod = foo + 1.0

    ds["Foo"] = foo_mod
    assert ds["Foo"].to_numpy()[0, 0] == 1.0


def test_ptp_deprecated() -> None:
    time = pd.date_range("2000-01-01", periods=3, freq="h")
    d = np.array([[1.0, 5.0], [4.0, 2.0], [3.0, 3.0]])
    ds = mikeio.Dataset.from_numpy([d, 2 * d], time, [ItemInfo("Foo"), ItemInfo("Bar")])
    with pytest.warns(FutureWarning, match=r"max\(\) - .*min\(\)") as record:
        result = ds.ptp()

    # one warning for the Dataset, not one per item
    assert len(record) == 1
    np.testing.assert_array_equal(result["Foo"].to_numpy(), [3.0, 3.0])
    np.testing.assert_array_equal(result["Bar"].to_numpy(), [6.0, 6.0])


def test_flipud_deprecated() -> None:
    nt = 2
    d = np.arange(nt * 100 * 30).reshape((nt, 100, 30)).astype(float)
    time = pd.date_range("2000-1-2", freq="h", periods=nt)
    items = [ItemInfo("Foo"), ItemInfo("Bar")]
    ds = mikeio.Dataset.from_numpy([d, d], time, items)

    dsud = ds.copy()
    with pytest.warns(FutureWarning, match="flipud") as record:
        dsud.flipud()

    # one warning for the Dataset, not one per item
    assert len(record) == 1
    assert dsud.shape == ds.shape
    assert dsud["Foo"].to_numpy()[0, 0, 0] == ds["Foo"].to_numpy()[0, -1, 0]
    # the Dataset that was flipped is a copy; the original is unchanged
    assert ds["Foo"].to_numpy()[0, 0, 0] == 0.0


def test_aggregation_dataset_no_time() -> None:
    dfs = mikeio.Dfsu2DH("tests/testdata/HD2D.dfsu")
    ds = dfs.read(time=-1, items=["Surface elevation", "Current speed"])

    ds2 = ds.max()
    assert ds2["Current speed"].values == pytest.approx(1.6463733)


def test_aggregations() -> None:
    ds = mikeio.read("tests/testdata/gebco_sound.dfs2")

    for axis in [0, 1, 2]:
        ds.mean(axis=axis)
        ds.nanmean(axis=axis)
        ds.nanmin(axis=axis)
        ds.nanmax(axis=axis)

    assert ds.mean().shape == (264, 216)
    assert ds.mean("time").shape == (264, 216)
    assert ds.mean("space").shape == (1,)

    with pytest.raises(ValueError, match="space"):
        ds.mean(axis="spaghetti")

    dsm = ds.mean(axis="time")
    assert dsm.geometry is not None


def test_to_dfs_extension_validation(tmp_path: Path) -> None:
    outfilename = tmp_path / "not_gonna_happen.dfs2"

    ds = mikeio.read(
        "tests/testdata/HD2D.dfsu", items=["Surface elevation", "Current speed"]
    )
    with pytest.raises(ValueError) as excinfo:
        ds.to_dfs(outfilename)

    assert "dfsu" in str(excinfo.value)


def test_quantile_axis1(ds1: Dataset) -> None:
    dsq = ds1.quantile(q=0.345, axis=1)
    assert dsq[0].to_numpy()[0] == 0.1
    assert dsq[1].to_numpy()[0] == 0.2

    assert dsq.n_items == ds1.n_items
    assert dsq.n_timesteps == ds1.n_timesteps

    # q as list
    dsq = ds1.quantile(q=[0.25, 0.75], axis=1)
    assert dsq.n_items == 2 * ds1.n_items
    assert "Quantile 0.75, " in dsq.items[1].name
    assert "Quantile 0.25, " in dsq.items[2].name


def test_quantile_axis0(ds1: Dataset) -> None:
    dsq = ds1.quantile(q=0.345)  # axis=0 is default
    assert dsq[0].to_numpy()[0] == 0.1
    assert dsq[1].to_numpy()[0] == 0.2

    assert dsq.n_items == ds1.n_items
    assert dsq.n_timesteps == 1
    assert dsq.shape[-1] == ds1.shape[-1]

    # q as list
    dsq = ds1.quantile(q=[0.25, 0.75], axis=0)
    assert dsq.n_items == 2 * ds1.n_items
    assert dsq[0].to_numpy()[0] == 0.1
    assert dsq[1].to_numpy()[0] == 0.1
    assert dsq[2].to_numpy()[0] == 0.2
    assert dsq[3].to_numpy()[0] == 0.2

    assert "Quantile 0.75, " in dsq.items[1].name
    assert "Quantile 0.25, " in dsq.items[2].name
    assert "Quantile 0.75, " in dsq.items[3].name


def test_nanquantile() -> None:
    q = 0.99
    fn = "tests/testdata/random.dfs0"  # has delete value
    ds = mikeio.read(fn)

    dsq1 = ds.quantile(q=q)
    dsq2 = ds.nanquantile(q=q)

    assert np.isnan(dsq1[0].to_numpy())
    assert not np.isnan(dsq2[0].to_numpy())

    qnt = np.quantile(ds[0].to_numpy(), q=q)
    nqnt = np.nanquantile(ds[0].to_numpy(), q=q)

    assert np.isnan(qnt)
    assert dsq2[0].to_numpy() == nqnt


def test_aggregate_across_items() -> None:
    ds = mikeio.read("tests/testdata/State_wlbc_north_err.dfs1")

    dsm = ds.mean(axis="items")

    assert isinstance(dsm, mikeio.Dataset)
    assert dsm.geometry == ds.geometry
    assert dsm.dims == ds.dims

    dsq = ds.quantile(q=[0.1, 0.5, 0.9], axis="items")
    assert isinstance(dsq, mikeio.Dataset)
    assert dsq[0].name == "Quantile 0.1"
    assert dsq[1].name == "Quantile 0.5"
    assert dsq[2].name == "Quantile 0.9"

    # TODO allow name to be specified similar to below


def test_aggregate_selected_items_dfsu_save_to_new_file(tmp_path: Path) -> None:
    ds = mikeio.read("tests/testdata/State_Area.dfsu", items="*Level*")

    assert ds.n_items == 5

    dsm = ds.max(axis="items", name="Max Water Level")  # add a nice name
    assert len(dsm) == 1
    assert dsm[0].name == "Max Water Level"
    assert dsm.geometry == ds.geometry
    assert dsm.dims == ds.dims
    assert dsm[0].type == ds[-1].type

    outfilename = tmp_path / "maxwl.dfsu"
    dsm.to_dfs(outfilename)


def test_copy() -> None:
    nt = 100
    d1 = np.zeros([nt, 100, 30]) + 1.5
    d2 = np.zeros([nt, 100, 30]) + 2.0

    data = [d1, d2]

    time = pd.date_range("2000-1-2", freq="h", periods=nt)
    items = [ItemInfo("Foo"), ItemInfo("Bar")]
    ds = mikeio.Dataset.from_numpy(data=data, time=time, items=items)

    assert len(ds.items) == 2
    assert len(ds.to_numpy()) == 2
    assert ds[0].name == "Foo"

    ds2 = ds.copy()

    ds2[0].name = "New name"

    assert ds2[0].name == "New name"
    assert ds[0].name == "Foo"


def test_dropna() -> None:
    nt = 10
    d1 = np.zeros([nt, 100, 30])
    d2 = np.zeros([nt, 100, 30])

    d1[9:] = np.nan
    d2[8:] = np.nan

    data = [d1, d2]

    time = pd.date_range("2000-1-2", freq="h", periods=nt)
    items = [ItemInfo("Foo"), ItemInfo("Bar")]
    ds = mikeio.Dataset.from_numpy(data=data, time=time, items=items)

    assert len(ds.items) == 2
    assert len(ds.to_numpy()) == 2

    ds2 = ds.dropna()

    assert ds2.n_timesteps == 8


def test_dropna_how_all() -> None:
    nt = 10
    d1 = np.zeros([nt, 100, 30])
    d2 = np.zeros([nt, 100, 30])

    d1[9:] = np.nan
    d2[8:] = np.nan

    time = pd.date_range("2000-1-2", freq="h", periods=nt)
    items = [ItemInfo("Foo"), ItemInfo("Bar")]
    ds = mikeio.Dataset.from_numpy(data=[d1, d2], time=time, items=items)

    # default drops a step where *any* item is missing
    assert ds.dropna().n_timesteps == 8

    # "all" only drops steps where *every* item is missing
    assert ds.dropna(how="all").n_timesteps == 9


def test_dropna_scattered_nans_are_kept() -> None:
    nt = 5
    d1 = np.zeros([nt, 100, 30])
    d1[:, 0, 0] = np.nan  # e.g. a land cell, missing in every time step

    time = pd.date_range("2000-1-2", freq="h", periods=nt)
    ds = mikeio.Dataset.from_numpy(data=[d1], time=time, items=[ItemInfo("Foo")])

    assert ds.dropna().n_timesteps == nt
    assert ds.dropna(how="all").n_timesteps == nt


def test_dropna_invalid_how() -> None:
    nt = 5
    d1 = np.zeros([nt, 100, 30])
    time = pd.date_range("2000-1-2", freq="h", periods=nt)
    ds = mikeio.Dataset.from_numpy(data=[d1], time=time, items=[ItemInfo("Foo")])

    with pytest.raises(ValueError, match="how"):
        ds.dropna(how="foo")  # type: ignore[arg-type]


def test_dfsu3d_dataset() -> None:
    filename = "tests/testdata/oresund_sigma_z.dfsu"

    dfsu = mikeio.Dfsu3D(filename)

    ds = dfsu.read()

    repr(ds)

    assert len(ds) == 2  # Salinity, Temperature

    dsagg = ds.nanmean(axis=0)  # Time averaged

    assert len(dsagg) == 2  # Salinity, Temperature

    assert dsagg[0].shape[0] == 17118

    assert dsagg.time[0] == ds.time[0]  # Time-averaged data index by start time

    ds_elm = dfsu.read(elements=[0])

    assert len(ds_elm) == 2  # Salinity, Temperature

    dss = ds_elm.squeeze()

    assert len(dss) == 2  # Salinity, Temperature


def test_items_data_mismatch() -> None:
    nt = 100
    d = np.zeros([nt, 100, 30]) + 1.0
    time = pd.date_range("2000-1-2", freq="h", periods=nt)
    items = [ItemInfo("Foo"), ItemInfo("Bar")]  # Two items is not correct!

    with pytest.raises(ValueError):
        mikeio.Dataset.from_numpy([d], time, items)


def test_time_data_mismatch() -> None:
    nt = 100
    d = np.zeros([nt, 100, 30]) + 1.0
    time = pd.date_range(
        "2000-1-2", freq="h", periods=nt + 1
    )  # 101 timesteps is not correct!
    items = [ItemInfo("Foo")]

    with pytest.raises(ValueError):
        mikeio.Dataset.from_numpy([d], time, items)


def test_properties_dfs2() -> None:
    filename = "tests/testdata/gebco_sound.dfs2"
    ds = mikeio.read(filename)

    assert ds.n_timesteps == 1
    assert ds.n_items == 1
    assert np.all(ds.shape == (1, 264, 216))
    assert ds.is_equidistant


def test_properties_dfsu() -> None:
    filename = "tests/testdata/oresund_vertical_slice.dfsu"
    ds = mikeio.read(filename)

    assert ds.n_timesteps == 3
    assert ds.start_time == datetime(1997, 9, 15, 21, 0, 0)
    assert ds.end_time == datetime(1997, 9, 16, 3, 0, 0)
    assert ds.timestep == (3 * 3600)
    assert ds.n_items == 2
    assert np.all(ds.shape == (3, 441))
    assert ds.is_equidistant


def test_create_infer_name_from_eum() -> None:
    nt = 100
    d = np.ones(nt)

    ds = mikeio.Dataset.from_numpy(
        data=[d],
        time=pd.date_range("2000-01-01", freq="h", periods=nt),
        items=[ItemInfo(EUMType.Wind_speed)],
    )

    assert isinstance(ds.items[0], ItemInfo)
    assert ds.items[0].type == EUMType.Wind_speed
    assert ds.items[0].name == "Wind speed"


def test_add_scalar(ds1: Dataset) -> None:
    ds2 = ds1 + 10.0
    assert np.all(ds2[0].to_numpy() - ds1[0].to_numpy() == 10.0)

    ds3 = 10.0 + ds1
    assert np.all(ds3[0].to_numpy() == ds2[0].to_numpy())
    assert np.all(ds3[1].to_numpy() == ds2[1].to_numpy())


def test_add_inconsistent_dataset(ds1: Dataset) -> None:
    ds2 = ds1[[0]]

    assert len(ds1) != len(ds2)

    with pytest.raises(ValueError):
        ds1 + ds2

    with pytest.raises(ValueError):
        ds1 * ds2


def test_add_bad_value(ds1: Dataset) -> None:
    with pytest.raises(TypeError):
        ds1 + ["one"]  # type: ignore


def test_multiple_bad_value(ds1: Dataset) -> None:
    with pytest.raises(TypeError):
        ds1 * ["pi"]  # type: ignore


def test_sub_scalar(ds1: Dataset) -> None:
    ds2 = ds1 - 10.0
    assert isinstance(ds2, mikeio.Dataset)
    assert np.all(ds1[0].to_numpy() - ds2[0].to_numpy() == 10.0)

    ds3 = 10.0 - ds1
    assert isinstance(ds3, mikeio.Dataset)
    assert np.all(ds3[0].to_numpy() == 9.9)
    assert np.all(ds3[1].to_numpy() == 9.8)


def test_mul_scalar(ds1: Dataset) -> None:
    ds2 = ds1 * 2.0
    assert np.all(ds2[0].to_numpy() * 0.5 == ds1[0].to_numpy())

    ds3 = 2.0 * ds1
    assert np.all(ds3[0].to_numpy() == ds2[0].to_numpy())
    assert np.all(ds3[1].to_numpy() == ds2[1].to_numpy())


def test_add_dataset(ds1: Dataset, ds2: Dataset) -> None:
    ds3 = ds1 + ds2
    assert np.all(ds3[0].to_numpy() == 1.1)
    assert np.all(ds3[1].to_numpy() == 2.2)

    ds4 = ds2 + ds1
    assert np.all(ds3[0].to_numpy() == ds4[0].to_numpy())
    assert np.all(ds3[1].to_numpy() == ds4[1].to_numpy())

    ds2b = ds2.copy()
    ds2b[0].item = ItemInfo(EUMType.Wind_Velocity)
    # item type does not match, but we don't care about the item type, item is defined by the first dataset
    ds3 = ds2b + ds1
    assert ds3.items[0].type == EUMType.Wind_Velocity
    assert ds3.items[0].name == ds2b.items[0].name

    ds4 = ds1 + ds2b
    assert ds4.items[0].type == EUMType.Undefined
    assert ds4.items[0].name == ds1.items[0].name
    ds2c = ds2.copy()
    tt = ds2c.time.to_numpy().copy()
    tt[-1] = tt[-1] + np.timedelta64(1, "s")
    ds2c.time = pd.DatetimeIndex(tt)
    with pytest.raises(ValueError):
        # time does not match
        ds1 + ds2c


def test_sub_dataset(ds1: Dataset, ds2: Dataset) -> None:
    ds3 = ds2 - ds1
    assert np.all(ds3[0].to_numpy() == 0.9)
    assert np.all(ds3[1].to_numpy() == 1.8)


def test_multiply_dataset(ds1: Dataset, ds2: Dataset) -> None:
    dsa = mikeio.Dataset(
        {
            "Foo": mikeio.DataArray(
                [1, 2, 3], item=mikeio.ItemInfo("Foo", EUMType.Water_Level)
            )
        }
    )
    dsb = mikeio.Dataset({"Foo": mikeio.DataArray([4, 5, 6])})
    dsr = dsa * dsb
    assert np.all(dsr["Foo"].to_numpy() == np.array([4, 10, 18]))
    assert dsr["Foo"].type == EUMType.Water_Level


def test_multiply_number_of_items_datasets_must_match() -> None:
    dsa = mikeio.Dataset(
        {"Foo": mikeio.DataArray([1, 2, 3]), "Bar": mikeio.DataArray([1, 2, 3])}
    )
    dsb = mikeio.Dataset({"Bar": mikeio.DataArray([4, 5, 6])})
    with pytest.raises(ValueError, match="Number of items"):
        dsa * dsb


def test_divide_dataset(ds1: Dataset, ds2: Dataset) -> None:
    ds_nom = mikeio.Dataset({"Foo": mikeio.DataArray([1, 2, 3])})
    ds_denom = mikeio.Dataset({"Foo": mikeio.DataArray([4, 5, 6])})
    ds3 = ds_nom / ds_denom
    assert np.all(ds3[0].to_numpy() == np.array([0.25, 0.4, 0.5]))


def test_divide_number_of_items_datasets_must_match() -> None:
    dsa = mikeio.Dataset(
        {"Foo": mikeio.DataArray([1, 2, 3]), "Bar": mikeio.DataArray([1, 2, 3])}
    )
    dsb = mikeio.Dataset({"Bar": mikeio.DataArray([4, 5, 6])})
    with pytest.raises(ValueError, match="Number of items"):
        dsa / dsb


def test_non_equidistant() -> None:
    nt = 4
    d = np.ones(nt)

    ds = mikeio.Dataset.from_numpy(
        data=[d],
        time=[
            datetime(2000, 1, 1),
            datetime(2001, 1, 1),
            datetime(2002, 1, 1),
            datetime(2003, 1, 1),
        ],
    )

    assert not ds.is_equidistant


def test_concat_dataarray_by_time() -> None:
    da1 = mikeio.read("tests/testdata/tide1.dfs1")[0]
    da2 = mikeio.read("tests/testdata/tide2.dfs1")[0]
    da3 = mikeio.DataArray.concat([da1, da2])

    assert da3.start_time == da1.start_time
    assert da3.start_time < da2.start_time
    assert da3.end_time == da2.end_time
    assert da3.end_time > da1.end_time
    assert da3.n_timesteps == 145
    assert da3.is_equidistant


def test_concat_dataarray_keep_first() -> None:
    da1 = mikeio.DataArray(
        data=np.array([1.0, 2.0, 3.0]), time=pd.date_range("2000-01-01", periods=3)
    )
    # another dataarray with partly overlapping time
    da2 = mikeio.DataArray(
        data=np.array([4.0, 5.0]), time=pd.date_range("2000-01-02", periods=2)
    )

    da3 = mikeio.DataArray.concat([da1, da2], keep="first")

    assert da3.n_timesteps == 3
    assert da3.to_numpy()[2] == 3.0


def test_concat_duplicate_timestamps_raises() -> None:
    # DA diagnostic output can have duplicate timestamps at correction times
    time = pd.DatetimeIndex(["2000-01-01", "2000-01-01", "2000-01-02"])
    ds1 = mikeio.Dataset.from_numpy(data=[np.zeros(3)], time=time)
    ds2 = mikeio.Dataset.from_numpy(
        data=[np.ones(2)], time=pd.date_range("2000-01-03", periods=2)
    )
    with pytest.raises(ValueError, match="duplicate timestamps"):
        mikeio.Dataset.concat([ds1, ds2])


def test_concat_invalid_keep_raises() -> None:
    ds1 = mikeio.read("tests/testdata/tide1.dfs1", time=[0, 1])
    ds2 = mikeio.read("tests/testdata/tide1.dfs1", time=[2, 3])
    with pytest.raises(ValueError, match="Invalid keep"):
        mikeio.Dataset.concat([ds1, ds2], keep="lasst")  # type: ignore


def test_concat_by_time() -> None:
    ds1 = mikeio.read("tests/testdata/tide1.dfs1")
    ds2 = mikeio.read("tests/testdata/tide2.dfs1") + 0.5  # add offset
    ds3 = mikeio.Dataset.concat([ds1, ds2])

    assert isinstance(ds3, mikeio.Dataset)
    assert len(ds1) == len(ds2) == len(ds3)
    assert ds3.start_time == ds1.start_time
    assert ds3.start_time < ds2.start_time
    assert ds3.end_time == ds2.end_time
    assert ds3.end_time > ds1.end_time
    assert ds3.n_timesteps == 145
    assert ds3.is_equidistant


def test_concat_by_time_ndim1() -> None:
    ds1 = mikeio.read("tests/testdata/tide1.dfs1").isel(x=0)
    ds2 = mikeio.read("tests/testdata/tide2.dfs1").isel(x=0)
    ds3 = mikeio.Dataset.concat([ds1, ds2])

    assert isinstance(ds3, mikeio.Dataset)
    assert len(ds1) == len(ds2) == len(ds3)
    assert ds3.start_time == ds1.start_time
    assert ds3.start_time < ds2.start_time
    assert ds3.end_time == ds2.end_time
    assert ds3.end_time > ds1.end_time
    assert ds3.n_timesteps == 145
    assert ds3.is_equidistant


def test_concat_by_time_inconsistent_shape_not_possible() -> None:
    ds1 = mikeio.read("tests/testdata/tide1.dfs1").isel(x=[0, 1])
    ds2 = mikeio.read("tests/testdata/tide2.dfs1").isel(x=[0, 1, 2])
    with pytest.raises(ValueError, match="Shape"):
        mikeio.Dataset.concat([ds1, ds2])


def test_concat_dataset_different_items_not_possible() -> None:
    ds1 = mikeio.read("tests/testdata/HD2D.dfsu")
    ds2 = mikeio.read("tests/testdata/HD2D.dfsu", items=[1, 2])
    with pytest.raises(ValueError, match="items"):
        mikeio.Dataset.concat([ds1, ds2])


# TODO: implement this
def test_concat_by_time_no_time() -> None:
    ds1 = mikeio.read("tests/testdata/tide1.dfs1", time=0)
    ds2 = mikeio.read("tests/testdata/tide2.dfs1", time=1)
    ds3 = mikeio.Dataset.concat([ds1, ds2])

    assert ds3.n_timesteps == 2


def test_concat_by_time_2() -> None:
    ds1 = mikeio.read("tests/testdata/tide1.dfs1", time=range(0, 12))
    ds2 = mikeio.read("tests/testdata/tide2.dfs1")
    ds3 = mikeio.Dataset.concat([ds1, ds2])

    assert ds3.n_timesteps == 109
    assert not ds3.is_equidistant

    # create concatd datasets in 8 chunks of 6 hours
    dsall = []
    for j in range(8):
        dsall.append(
            mikeio.read(
                "tests/testdata/tide1.dfs1", time=range(j * 12, 1 + (j + 1) * 12)
            )
        )
    ds4 = mikeio.Dataset.concat(dsall)
    assert len(dsall) == 8
    assert ds4.n_timesteps == 97
    assert ds4.is_equidistant


def test_renamed_dataset_has_updated_names(ds1: mikeio.Dataset) -> None:
    ds2 = ds1.rename(dict(Foo="Baz"))
    assert "Foo" not in ds2
    assert isinstance(ds2["Baz"], mikeio.DataArray)


def test_merge_by_item() -> None:
    ds1 = mikeio.read("tests/testdata/tide1.dfs1")
    ds2 = mikeio.read("tests/testdata/tide1.dfs1")
    old_name = ds2[0].name
    new_name = old_name + " v2"
    # ds2[0].name = ds2[0].name + " v2"
    ds2 = ds2.rename({old_name: new_name})
    ds3 = mikeio.Dataset.merge([ds1, ds2])

    assert isinstance(ds3, mikeio.Dataset)
    assert ds3.n_items == 2
    assert ds3[1].name == ds1[0].name + " v2"


def test_merge_must_have_same_time() -> None:
    ds1 = mikeio.Dataset(
        {
            "Foo": mikeio.DataArray(
                data=np.ones(10), time=pd.date_range("2000-01-01", periods=10)
            )
        }
    )
    ds2 = mikeio.Dataset(
        {
            "Bar": mikeio.DataArray(
                data=np.ones(10), time=pd.date_range("2100-01-01", periods=10)
            )
        }
    )
    with pytest.raises(ValueError, match="timesteps"):
        mikeio.Dataset.merge([ds1, ds2])


def test_merge_by_item_dfsu_3d() -> None:
    ds1 = mikeio.read("tests/testdata/oresund_sigma_z.dfsu", items=[0])
    assert ds1.n_items == 1
    ds2 = mikeio.read("tests/testdata/oresund_sigma_z.dfsu", items=[1])
    assert ds2.n_items == 1

    ds3 = mikeio.Dataset.merge([ds1, ds2])

    assert isinstance(ds3, mikeio.Dataset)
    itemnames = [x.name for x in ds3.items]
    assert "Salinity" in itemnames
    assert "Temperature" in itemnames
    assert ds3.n_items == 2


def test_to_numpy(ds2: Dataset) -> None:
    X = ds2.to_numpy()

    assert X.shape == (ds2.n_items,) + ds2.shape
    assert isinstance(X, np.ndarray)


def test_concat() -> None:
    filename = "tests/testdata/HD2D.dfsu"
    dss1 = mikeio.read(filename, time=[0, 1])
    dss2 = mikeio.read(filename, time=[2, 3])
    dss3 = mikeio.Dataset.concat([dss1, dss2])

    assert dss1.n_items == dss2.n_items == dss3.n_items
    assert dss3.n_timesteps == (dss1.n_timesteps + dss2.n_timesteps)
    assert dss3.start_time == dss1.start_time
    assert dss3.end_time == dss2.end_time
    assert isinstance(dss1.geometry, mikeio.spatial.GeometryFM2D)
    assert isinstance(dss3.geometry, mikeio.spatial.GeometryFM2D)
    assert dss3.geometry.n_elements == dss1.geometry.n_elements


def test_concat_dfsu3d() -> None:
    filename = "tests/testdata/basin_3d.dfsu"
    ds = mikeio.read(filename)
    ds1 = mikeio.read(filename, time=[0, 1])
    ds2 = mikeio.read(filename, time=[1, 2])
    ds3 = mikeio.Dataset.concat([ds1, ds2])

    assert ds1.n_items == ds2.n_items == ds3.n_items
    assert ds3.start_time == ds.start_time
    assert ds3.end_time == ds.end_time
    assert isinstance(ds1.geometry, mikeio.spatial.GeometryFM3D)
    assert isinstance(ds3.geometry, mikeio.spatial.GeometryFM3D)
    assert ds3.geometry.n_elements == ds1.geometry.n_elements
    assert ds3.z.nodes.shape == ds.z.nodes.shape
    assert np.all(ds3.z.nodes == ds.z.nodes)


def test_concat_dfsu3d_single_timesteps() -> None:
    filename = "tests/testdata/basin_3d.dfsu"
    mikeio.read(filename)
    ds1 = mikeio.read(filename, time=0)
    ds2 = mikeio.read(filename, time=2)
    ds3 = mikeio.Dataset.concat([ds1, ds2])

    assert ds1.n_items == ds2.n_items == ds3.n_items
    assert ds3.start_time == ds1.start_time
    assert ds3.end_time == ds2.end_time


def test_concat_dfs2_single_timesteps() -> None:
    filename = "tests/testdata/single_row.dfs2"
    mikeio.read(filename)
    ds1 = mikeio.read(filename, time=0)
    ds2 = mikeio.read(filename, time=2)
    ds3 = mikeio.Dataset.concat([ds1, ds2])

    assert ds1.n_items == ds2.n_items == ds3.n_items
    assert ds3.start_time == ds1.start_time
    assert ds3.end_time == ds2.end_time
    assert ds3.n_timesteps == 2


def test_merge_same_name_error() -> None:
    filename = "tests/testdata/HD2D.dfsu"
    ds1 = mikeio.read(filename, items=0)
    ds2 = mikeio.read(filename, items=0)

    assert ds1.items[0].name == ds2.items[0].name

    with pytest.raises(ValueError):
        mikeio.Dataset.merge([ds1, ds2])


def test_incompatible_data_not_allowed() -> None:
    da1 = mikeio.read("tests/testdata/HD2D.dfsu")[0]
    da2 = mikeio.read("tests/testdata/oresundHD_run1.dfsu")[1]

    with pytest.raises(ValueError) as excinfo:
        mikeio.Dataset([da1, da2])

    assert "shape" in str(excinfo.value).lower()


def test_setitem_incompatible_data_not_allowed() -> None:
    ds1 = mikeio.read("tests/testdata/HD2D.dfsu")
    da2 = mikeio.read("tests/testdata/oresundHD_run1.dfsu")[1]

    with pytest.raises(ValueError) as excinfo:
        ds1["foo"] = da2

    assert "shape" in str(excinfo.value).lower()


def test_xzy_selection() -> None:
    # select in space via x,y,z coordinates test
    filename = "tests/testdata/oresund_sigma_z.dfsu"
    ds = mikeio.read(filename)

    with pytest.raises(OutsideModelDomainError):
        ds.sel(x=340000, y=15.75, z=0)


def test_layer_selection() -> None:
    # select layer test
    filename = "tests/testdata/oresund_sigma_z.dfsu"
    ds = mikeio.read(filename)

    dss_layer = ds.sel(layers=0)
    # should not be layered after selection
    assert type(dss_layer.geometry) is mikeio.spatial.GeometryFM2D


def test_time_selection() -> None:
    # select time test
    nt = 100
    data = []
    d = np.zeros(nt)
    data.append(d)
    time = pd.date_range("2000-1-2", freq="h", periods=nt)
    items = [ItemInfo("Foo")]
    ds = mikeio.Dataset.from_numpy(data=data, time=time, items=items)

    # check for string input
    dss_t = ds.sel(time="2000-01-05")
    # and index based
    dss_tix = ds.sel(time=80)

    assert dss_t.shape == (24,)
    assert len(dss_tix) == 1


def test_create_dataset_with_many_items() -> None:
    n_items = 800
    nt = 2
    time = pd.date_range("2000", freq="h", periods=nt)

    das = []

    for i in range(n_items):
        x = np.ones(nt)
        da = mikeio.DataArray(data=x, time=time, item=mikeio.ItemInfo(f"Item {i + 1}"))
        das.append(da)

    ds = mikeio.Dataset(das)

    assert ds.n_items == n_items


def test_create_array_with_defaults_from_dataset() -> None:
    filename = "tests/testdata/oresund_sigma_z.dfsu"
    ds: mikeio.Dataset = mikeio.read(filename)

    values = np.zeros(ds["Temperature"].shape)

    da = ds.create_data_array(values)

    assert isinstance(da, mikeio.DataArray)
    assert da.geometry == ds.geometry
    assert all(da.time == ds.time)
    assert da.item.type == mikeio.EUMType.Undefined

    da_name = ds.create_data_array(values, name="Foo")

    assert isinstance(da, mikeio.DataArray)
    assert da_name.geometry == ds.geometry
    assert da_name.item.type == mikeio.EUMType.Undefined
    assert da_name.name == "Foo"

    da_eum = ds.create_data_array(
        values, item=mikeio.ItemInfo("TS", mikeio.EUMType.Temperature)
    )

    assert isinstance(da_eum, mikeio.DataArray)
    assert da_eum.geometry == ds.geometry
    assert da_eum.item.type == mikeio.EUMType.Temperature


def test_dataset_plot(ds1: Dataset) -> None:
    ax = ds1.isel(x=0).plot()
    assert len(ax.lines) == 2
    ds2 = ds1 + 0.01
    ax = ds2.isel(x=-1).plot(ax=ax)
    assert len(ax.lines) == 4


def test_interp_na() -> None:
    time = pd.date_range("2000", periods=5, freq="D")
    da = mikeio.DataArray(
        data=np.array([np.nan, 1.0, np.nan, np.nan, 4.0]),
        time=time,
        item=ItemInfo(name="Foo"),
    )
    da2 = mikeio.DataArray(
        data=np.array([np.nan, np.nan, np.nan, 4.0, 4.0]),
        time=time,
        item=ItemInfo(name="Bar"),
    )

    ds = mikeio.Dataset([da, da2])

    dsi = ds.interp_na()
    assert np.isnan(dsi["Foo"].to_numpy()[0])
    assert dsi["Foo"].to_numpy()[2] == pytest.approx(2.0)

    dsi = ds.interp_na(fill_value="extrapolate")
    assert dsi["Foo"].to_numpy()[0] == pytest.approx(0.0)
    assert dsi["Bar"].to_numpy()[2] == pytest.approx(4.0)


def test_plot_scatter() -> None:
    ds = mikeio.read("tests/testdata/oresund_sigma_z.dfsu", time=0)
    ds.plot.scatter(x="Salinity", y="Temperature", title="S-vs-T")


def test_select_single_timestep_preserves_dt() -> None:
    ds = mikeio.read("tests/testdata/tide1.dfs1")
    assert ds.timestep == pytest.approx(1800.0)
    ds2 = ds.isel(time=-1)
    assert ds2.timestep == pytest.approx(1800.0)
    assert ds2[0].timestep == pytest.approx(1800.0)


def test_select_multiple_spaced_timesteps_uses_proper_dt(tmp_path: Path) -> None:
    ds = mikeio.read("tests/testdata/tide1.dfs1")
    assert ds.timestep == pytest.approx(1800.0)
    ds2 = ds.isel(time=[0, 2, 4])
    assert ds2.timestep == pytest.approx(3600.0)


def test_read_write_single_timestep_preserves_dt(tmp_path: Path) -> None:
    fn = "tests/testdata/oresund_sigma_z.dfsu"
    dfs = mikeio.Dfsu3D(fn)
    assert dfs.timestep == pytest.approx(10800.0)

    ds = dfs.read(time=[0])
    assert ds.timestep == pytest.approx(dfs.timestep)

    outfn = tmp_path / "single.dfsu"
    ds.to_dfs(outfn)

    dfs2 = mikeio.Dfsu3D(outfn)
    assert dfs2.timestep == pytest.approx(10800.0)


def test_fillna() -> None:
    ds = mikeio.Dataset(
        {
            "foo": mikeio.DataArray(np.array([np.nan, 1.0])),
            "bar": mikeio.DataArray(np.array([2.0, np.nan])),
            "baz": mikeio.DataArray(np.array([2.0, 3.0])),
        }
    )
    assert np.isnan(ds["foo"].to_numpy()[0])
    assert np.isnan(ds["bar"].to_numpy()[-1])

    ds_filled = ds.fillna()

    assert ds_filled["foo"].to_numpy()[0] == pytest.approx(0.0)
    assert ds_filled["bar"].to_numpy()[-1] == pytest.approx(0.0)

    # original dataset is not modified
    assert np.isnan(ds["foo"].to_numpy()[0])


def test_astype() -> None:
    ds = mikeio.Dataset(
        {
            "foo": mikeio.DataArray(np.array([1.0, 2.0], dtype=np.float32)),
            "bar": mikeio.DataArray(np.array([3.0, 4.0], dtype=np.float32)),
        }
    )

    ds64 = ds.astype(np.float64)

    assert ds64["foo"].to_numpy().dtype == np.float64
    assert ds64["bar"].to_numpy().dtype == np.float64

    # original dataset is not modified
    assert ds["foo"].to_numpy().dtype == np.float32


def test_safe_name() -> None:
    from mikeio.dataset._dataset import _to_safe_name

    good_name = "MSLP"

    assert _to_safe_name(good_name) == good_name

    bad_name = "MSLP., 1:st level\n 2nd chain"
    safe_name = "MSLP_1_st_level_2nd_chain"
    assert _to_safe_name(bad_name) == safe_name


# === Title propagation tests ===


@pytest.fixture
def titled_ds() -> Dataset:
    nt = 10
    ne = 7
    d1 = np.zeros([nt, ne]) + 0.1
    d2 = np.zeros([nt, ne]) + 0.2
    data = [d1, d2]
    time = pd.date_range(start=datetime(2000, 1, 1), freq="s", periods=nt)
    items = [ItemInfo("Foo"), ItemInfo("Bar")]
    return Dataset.from_numpy(
        data=data,
        time=time,
        items=items,
        geometry=mikeio.Grid1D(nx=7, dx=1),
        title="Test Title",
    )


def test_title_default_empty() -> None:
    ds = Dataset.from_numpy(
        data=[np.zeros(5)],
        time=pd.date_range("2000", periods=5, freq="s"),
        items=[ItemInfo("X")],
    )
    assert ds.title == ""


def test_title_property(titled_ds: Dataset) -> None:
    assert titled_ds.title == "Test Title"
    titled_ds.title = "New Title"
    assert titled_ds.title == "New Title"


def test_title_preserved_isel(titled_ds: Dataset) -> None:
    assert titled_ds.isel(time=0).title == "Test Title"
    assert titled_ds.isel(time=slice(0, 3)).title == "Test Title"
    assert titled_ds.isel(x=0).title == "Test Title"


def test_title_preserved_sel(titled_ds: Dataset) -> None:
    assert titled_ds.sel(time=titled_ds.time[0]).title == "Test Title"


def test_title_preserved_squeeze(titled_ds: Dataset) -> None:
    ds = titled_ds.isel(x=0)
    assert ds.squeeze().title == "Test Title"


def test_title_preserved_fillna(titled_ds: Dataset) -> None:
    assert titled_ds.fillna(0.0).title == "Test Title"


def test_title_preserved_dropna(titled_ds: Dataset) -> None:
    assert titled_ds.dropna().title == "Test Title"


def test_title_preserved_interp_time(titled_ds: Dataset) -> None:
    assert titled_ds.interp_time(dt=2).title == "Test Title"


def test_title_preserved_aggregate(titled_ds: Dataset) -> None:
    assert titled_ds.aggregate(axis="time").title == "Test Title"
    assert titled_ds.aggregate(axis="items").title == "Test Title"


def test_title_preserved_concat(titled_ds: Dataset) -> None:
    ds2 = titled_ds.copy()
    ds2.time = pd.date_range(start=datetime(2000, 1, 2), freq="s", periods=10)
    result = Dataset.concat([titled_ds, ds2])
    assert result.title == "Test Title"


def test_title_preserved_merge(titled_ds: Dataset) -> None:
    ds_a = titled_ds[["Foo"]]
    ds_b = titled_ds[["Bar"]]
    result = Dataset.merge([ds_a, ds_b])
    assert result.title == "Test Title"


def test_title_preserved_arithmetic(titled_ds: Dataset) -> None:
    assert (titled_ds + 1).title == "Test Title"
    assert (titled_ds * 2).title == "Test Title"
    assert (titled_ds - titled_ds).title == "Test Title"


def test_title_preserved_getitem(titled_ds: Dataset) -> None:
    assert titled_ds[["Foo"]].title == "Test Title"
    assert titled_ds[["Foo", "Bar"]].title == "Test Title"


def test_title_preserved_copy(titled_ds: Dataset) -> None:
    assert titled_ds.copy().title == "Test Title"


def test_title_in_repr(titled_ds: Dataset) -> None:
    r = repr(titled_ds)
    assert "title: Test Title" in r


def test_title_not_in_repr_when_empty() -> None:
    ds = Dataset.from_numpy(
        data=[np.zeros(5)],
        time=pd.date_range("2000", periods=5, freq="s"),
        items=[ItemInfo("X")],
    )
    assert "title:" not in repr(ds)


# === Custom block tests ===


def _tiny_ds(**kwargs: Any) -> Dataset:
    return Dataset.from_numpy(
        data=[np.zeros(5)],
        time=pd.date_range("2000", periods=5, freq="s"),
        items=[ItemInfo("X")],
        **kwargs,
    )


@pytest.fixture
def blocks_ds() -> Dataset:
    """Grid2D dataset with a custom block, so isel(y=0) changes the geometry type."""
    nt, ny, nx = 6, 3, 4
    data = [np.zeros([nt, ny, nx]) + 0.1, np.zeros([nt, ny, nx]) + 0.2]
    return Dataset.from_numpy(
        data=data,
        time=pd.date_range(start=datetime(2000, 1, 1), freq="s", periods=nt),
        items=[ItemInfo("Foo"), ItemInfo("Bar")],
        geometry=mikeio.Grid2D(nx=nx, dx=1.0, ny=ny, dy=1.0, projection="UTM-33"),
        title="Test Title",
        custom_blocks={
            "M21_Misc": np.array([0, 0, -900, 10, 0, 0, 0], dtype=np.float32)
        },
    )


def test_custom_blocks_default_empty() -> None:
    assert _tiny_ds().custom_blocks == {}


def test_custom_blocks_setter_replaces_all(blocks_ds: Dataset) -> None:
    blocks_ds.custom_blocks = {"Other": np.array([1.0], dtype=np.float32)}
    assert list(blocks_ds.custom_blocks) == ["Other"]

    blocks_ds.custom_blocks = {}
    assert blocks_ds.custom_blocks == {}


def test_custom_blocks_setter_copies_the_input_value() -> None:
    """A Dataset owns its blocks, so an assigned value is copied."""
    values = np.array([1.0, 2.0], dtype=np.float32)
    ds = _tiny_ds(custom_blocks={"B": values})

    assert ds.custom_blocks["B"] is not values
    assert not np.shares_memory(ds.custom_blocks["B"], values)

    values[0] = 99.0  # editing the caller's array does not reach the Dataset
    assert ds.custom_blocks["B"][0] == pytest.approx(1.0)


def test_custom_blocks_setter_stores_values_as_given(blocks_ds: Dataset) -> None:
    """What a block may hold is a dfs matter, checked when a file is written.

    A Dataset therefore keeps whatever it was handed - unconverted, and unchecked
    even when it could never be written. The write-time tests in test_dfs2.py are
    where the rules live.
    """
    blocks_ds.custom_blocks = {
        "List": [0, 0, -900, 10, 0, 0, 0],  # no dtype until it is written
        "Ints": np.array([1, 2], dtype=np.int64),  # a dtype dfs cannot store
        "2D": np.zeros((2, 2), dtype=np.float32),
        "": np.array([1.0], dtype=np.float32),  # not even a usable name
    }

    assert blocks_ds.custom_blocks["List"] == [0, 0, -900, 10, 0, 0, 0]
    assert blocks_ds.custom_blocks["Ints"].dtype == np.int64
    assert blocks_ds.custom_blocks["2D"].shape == (2, 2)
    assert list(blocks_ds.custom_blocks) == ["List", "Ints", "2D", ""]


def test_custom_blocks_editable_in_place(blocks_ds: Dataset) -> None:
    blocks_ds.custom_blocks["M21_Misc"][3] = -5.0
    assert blocks_ds.custom_blocks["M21_Misc"][3] == pytest.approx(-5.0)

    blocks_ds.custom_blocks["New"] = np.array([1.0], dtype=np.float32)
    assert sorted(blocks_ds.custom_blocks) == ["M21_Misc", "New"]

    del blocks_ds.custom_blocks["M21_Misc"]
    assert list(blocks_ds.custom_blocks) == ["New"]


def test_custom_blocks_carried_through_dataset_operations(blocks_ds: Dataset) -> None:
    """Blocks propagate blindly, values intact, through operations returning a Dataset.

    A few representative operations, not an exhaustive sweep: the point is the
    rule, not the catalogue. That the values survive all the way to disk is
    proven by the round-trip tests in test_custom_blocks.py, which read them back
    from the written file.
    """
    expected = blocks_ds.custom_blocks["M21_Misc"].copy()

    ds2 = blocks_ds.copy()
    ds2.time = pd.date_range(start=datetime(2000, 1, 2), freq="s", periods=6)

    derived = [
        blocks_ds.isel(time=0),
        blocks_ds.sel(time=blocks_ds.time[0]),
        blocks_ds + 1,
        blocks_ds[["Foo"]],
        blocks_ds.copy(),
        Dataset.concat([blocks_ds, ds2]),
        # ... including operations that change the geometry type, after which a
        # block may no longer describe the result. Fixing that is the user's job.
        blocks_ds.isel(y=0),  # Grid2D -> Grid1D
        blocks_ds.mean(axis="space"),  # -> 0D
        # selecting down to zero items must not crash on the item-less geometry
        blocks_ds[[]],
    ]

    for ds in derived:
        assert ds.custom_blocks.keys() == {"M21_Misc"}
        np.testing.assert_array_equal(ds.custom_blocks["M21_Misc"], expected)


def test_custom_blocks_of_derived_dataset_are_copies(blocks_ds: Dataset) -> None:
    """Every Dataset owns its blocks, so editing a derived one leaves the source alone."""
    for derived in (blocks_ds.isel(time=0), blocks_ds * 2, blocks_ds[["Foo"]]):
        block = derived.custom_blocks["M21_Misc"]
        assert block is not blocks_ds.custom_blocks["M21_Misc"]
        np.testing.assert_array_equal(block, blocks_ds.custom_blocks["M21_Misc"])

        block[3] = 999.0
        assert blocks_ds.custom_blocks["M21_Misc"][3] == pytest.approx(10.0)

        # the dict is a new one too, so adding a block does not add it to the source
        derived.custom_blocks["Extra"] = np.array([1.0], dtype=np.float32)
        assert "Extra" not in blocks_ds.custom_blocks


@pytest.mark.parametrize("validate", [True, False])
def test_validate_argument_is_deprecated(ds1: Dataset, validate: bool) -> None:
    das = list(ds1)

    with pytest.warns(FutureWarning, match="validate argument is deprecated"):
        Dataset(das, validate=validate)


def test_validate_false_still_validates() -> None:
    da1 = mikeio.read("tests/testdata/HD2D.dfsu")[0]
    da2 = mikeio.read("tests/testdata/oresundHD_run1.dfsu")[1]

    with pytest.warns(FutureWarning, match="validate argument is deprecated"):
        with pytest.raises(ValueError, match="shape"):
            Dataset([da1, da2], validate=False)


def test_from_numpy_validate_false_is_deprecated() -> None:
    time = pd.date_range(start=datetime(2000, 1, 1), freq="s", periods=3)

    with pytest.warns(FutureWarning, match="validate argument is deprecated"):
        Dataset.from_numpy(
            data=[np.zeros((3, 7))], time=time, items=[ItemInfo("Foo")], validate=False
        )


def test_different_geometry_of_same_type_not_allowed() -> None:
    time = pd.date_range(start=datetime(2000, 1, 1), freq="s", periods=3)
    da1 = mikeio.DataArray(
        data=np.zeros((3, 7)),
        time=time,
        item=ItemInfo("Foo"),
        geometry=mikeio.Grid1D(nx=7, dx=1.0),
    )
    da2 = mikeio.DataArray(
        data=np.zeros((3, 7)),
        time=time,
        item=ItemInfo("Bar"),
        geometry=mikeio.Grid1D(nx=7, dx=2.0),
    )

    with pytest.raises(ValueError, match="geometries must be the same"):
        Dataset([da1, da2])


def test_dataset_from_the_wrong_type_raises_type_error() -> None:
    with pytest.raises(TypeError, match="list of DataArrays"):
        mikeio.Dataset(np.zeros(3))  # type: ignore[arg-type]
