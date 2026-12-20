from __future__ import annotations
import warnings
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from typing import Any, Literal, Sequence, overload

import numpy as np
import pandas as pd
from mikecore.DfsFile import TimeAxisType
from mikecore.DfsFactory import DfsFactory
from mikecore.DfsuBuilder import DfsuBuilder
from mikecore.DfsuFile import DfsuFile, DfsuFileType
from mikecore.DfsFileFactory import DfsFileFactory
from mikecore.eum import eumQuantity, eumUnit
from tqdm import trange

from mikeio.spatial._distance import xy_to_bbox

from warnings import deprecated
from .._version import __dfs_version__
from ..dataset import Dataset
from ..dfs._dfs import (
    _TimeAxisInfo,
    _get_item_info,
    _opened,
    _read_item_time_steps,
    _select_items,
    _valid_item_numbers,
    _valid_timesteps,
)
from ..spatial import (
    GeometryFM2D,
)
from ..spatial import Grid2D
from .._track import _extract_track
from ._topology import get_elements_from_source, get_nodes_from_source
from ..eum import ItemInfo, TimeStepUnit
from .._options import _item_txt, _show_progress
from .._path import normalize_output_path, normalize_path


def write_dfsu(filename: str | Path, data: Dataset, title: str = "") -> None:
    """Write a dfsu file.

    Parameters
    ----------
    filename: str
        dfsu filename
    data: Dataset
        Dataset to be written
    title: str, optional
        Title of the dfsu file (default: "")

    """
    filename = normalize_output_path(filename)

    geometry = data.geometry
    dfsu_filetype = DfsuFileType.Dfsu2D

    if geometry.is_layered or geometry.is_spectral:
        dfsu_filetype = geometry._type.value

    xn = geometry.node_coordinates[:, 0]
    yn = geometry.node_coordinates[:, 1]
    zn = geometry.node_coordinates[:, 2]

    elem_table = [np.array(e) + 1 for e in geometry.element_table]

    builder = DfsuBuilder.Create(dfsu_filetype)
    if dfsu_filetype in (
        DfsuFileType.Dfsu3DSigma,
        DfsuFileType.Dfsu3DSigmaZ,
        DfsuFileType.DfsuVerticalColumn,
        DfsuFileType.DfsuVerticalProfileSigma,
        DfsuFileType.DfsuVerticalProfileSigmaZ,
    ):
        builder.SetNumberOfSigmaLayers(geometry.n_sigma_layers)

    if dfsu_filetype in (
        DfsuFileType.DfsuSpectral0D,
        DfsuFileType.DfsuSpectral1D,
        DfsuFileType.DfsuSpectral2D,
    ):
        builder.SetFrequencies(geometry.frequencies)
        # TODO should directions always be converted to radians
        builder.SetDirections(np.deg2rad(geometry.directions))

    builder.SetNodes(xn, yn, zn, geometry.codes)
    builder.SetElements(elem_table)
    if geometry._submesh_type is not None:
        builder.SetSubMeshType(geometry._submesh_type)

    factory = DfsFactory()
    proj = factory.CreateProjection(geometry.projection_string)
    builder.SetProjection(proj)

    if data.is_equidistant:
        temporal_axis = factory.CreateTemporalEqCalendarAxis(
            TimeStepUnit.SECOND, data.time[0], 0, data.timestep
        )
    else:
        temporal_axis = factory.CreateTemporalNonEqCalendarAxis(
            TimeStepUnit.SECOND, data.time[0]
        )
    builder.SetTemporalAxis(temporal_axis)
    builder.SetZUnit(eumUnit.eumUmeter)

    for item in data.items:
        builder.AddDynamicItem(item.name, eumQuantity.Create(item.type, item.unit))

    builder.FileTitle = title
    builder.ApplicationTitle = "mikeio"
    builder.ApplicationVersion = __dfs_version__
    with _opened(builder.CreateFile(filename)) as dfs:
        write_dfsu_data(dfs, data, geometry.is_layered)


def write_dfsu_data(dfs: DfsuFile, ds: Dataset, is_layered: bool) -> None:
    n_time_steps = len(ds.time)
    data = ds

    if data.is_equidistant:
        t_rel = np.zeros(data.n_timesteps)
    else:
        t_rel = (data.time - data.time[0]).total_seconds()

    for i in trange(n_time_steps, disable=not _show_progress()):
        if is_layered:
            zn_all = data.z.nodes
            if "time" in data.dims:
                zn = zn_all[i]
            else:
                zn = zn_all
            dfs.WriteItemTimeStepNext(t_rel[i], zn.astype(np.float32))
        for da in data:
            if "time" in data.dims:
                d = da.to_numpy()[i, :]
            else:
                d = da.to_numpy()
            d = d.copy()  # to avoid modifying the input
            d[np.isnan(d)] = data.deletevalue

            if d.ndim != 1:
                d = np.moveaxis(d, 0, -1)
                d = d.reshape(-1)

            dfs.WriteItemTimeStepNext(t_rel[i], d.astype(np.float32))


def _validate_elements_and_geometry_sel(elements: Any, **kwargs: Any) -> None:
    """Check that only one of elements, area, x, y is selected."""
    used_kwargs = [key for key, val in kwargs.items() if val is not None]

    if elements is not None and len(used_kwargs) > 0:
        raise ValueError(f"Cannot select both {used_kwargs} and elements!")

    if "area" in used_kwargs and ("x" in used_kwargs or "y" in used_kwargs):
        raise ValueError("Cannot select both x,y and area!")


@dataclass
class _DfsuInfo:
    filename: str
    type: DfsuFileType
    start_time: datetime
    equidistant: bool
    timestep: float
    n_timesteps: int
    items: list[ItemInfo]
    deletevalue: float
    title: str
    time_axis: _TimeAxisInfo


def _get_dfsu_info(filename: str | Path) -> _DfsuInfo:
    filename = normalize_path(filename)
    path = Path(filename)
    if not path.exists():
        raise FileNotFoundError(f"file {path} does not exist!")
    with _opened(DfsuFile.Open(filename)) as dfs:
        time_axis = dfs.FileInfo.TimeAxis
        return _DfsuInfo(
            filename=filename,
            type=DfsuFileType(dfs.DfsuFileType),
            timestep=dfs.TimeStepInSeconds,
            equidistant=time_axis.TimeAxisType == TimeAxisType.CalendarEquidistant,
            n_timesteps=dfs.NumberOfTimeSteps,
            items=_get_item_info(dfs.ItemInfo),
            start_time=time_axis.StartDateTime,
            deletevalue=dfs.DeleteValueFloat,
            title=dfs.FileInfo.FileTitle,
            time_axis=_TimeAxisInfo.from_mikecore(time_axis),
        )


class Dfsu2DH:
    """Class for reading/writing dfsu 2d horizontal files.

    Parameters
    ----------
    filename:
        Path to dfsu file

    """

    def __init__(self, filename: str | Path) -> None:
        info = _get_dfsu_info(filename)
        self._filename = info.filename
        self._type = info.type
        self._deletevalue = info.deletevalue
        self._equidistant = info.equidistant
        self._start_time = info.start_time
        self._timestep = info.timestep
        self._n_timesteps = info.n_timesteps
        self._items = info.items
        self._title = info.title
        self._time_axis = info.time_axis
        self._geometry = self._read_geometry(self._filename)

    def __repr__(self) -> str:
        out = [f"<mikeio.{self.__class__.__name__}>"]

        out.append(f"number of elements: {self.geometry.n_elements}")
        out.append(f"number of nodes: {self.geometry.n_nodes}")
        out.append(f"projection: {self.geometry.projection_string}")
        out.extend(_item_txt(self.items))
        if self.n_timesteps == 1:
            out.append(f"time: time-invariant file (1 step) at {self.time[0]}")
        else:
            out.append(
                f"time: {str(self.time[0])} - {str(self.time[-1])} ({self.n_timesteps} records)"
            )
        return str.join("\n", out)

    # TODO change to GeometryFM2D
    @property
    def geometry(self) -> Any:
        """Flexible Mesh Geometry of the file (e.g. [](`mikeio.spatial.GeometryFM2D`))."""
        return self._geometry

    @property
    def deletevalue(self) -> float:
        """File delete value."""
        return self._deletevalue

    @property
    def n_items(self) -> int:
        """Number of items."""
        return len(self.items)

    @property
    def items(self) -> list[ItemInfo]:
        """List of items."""
        return self._items

    @property
    def start_time(self) -> datetime:
        """File start time."""
        return self._start_time

    @property
    def n_timesteps(self) -> int:
        """Number of time steps."""
        return self._n_timesteps

    @property
    def timestep(self) -> float:
        """Time step size in seconds."""
        return self._timestep

    @property
    def end_time(self) -> pd.Timestamp:
        """File end time."""
        if self._equidistant:
            return self.time[-1]
        else:
            # read the last timestep
            ds = self.read(items=0, time=-1)
            return ds.time[-1]

    @property
    def time(self) -> pd.DatetimeIndex:
        """File time axis (only available for equidistant files; otherwise read the data)."""
        if self._equidistant:
            return pd.date_range(
                start=self.start_time,
                periods=self.n_timesteps,
                freq=f"{int(self.timestep)}s",
            )
        else:
            raise NotImplementedError(
                "Non-equidistant time axis. Read the data to get time."
            )

    @property
    def title(self) -> str:
        """File title."""
        return self._title

    @staticmethod
    def _read_geometry(filename: str) -> GeometryFM2D:
        with _opened(DfsuFile.Open(filename)) as dfs:
            dfsu_type = DfsuFileType(dfs.DfsuFileType)

            node_table = get_nodes_from_source(dfs)
            el_table = get_elements_from_source(dfs)

            geometry = GeometryFM2D(
                node_coordinates=node_table.coordinates,
                element_table=el_table.connectivity,
                codes=node_table.codes,
                projection=dfs.Projection.WKTString,
                dfsu_type=dfsu_type,
                element_ids=el_table.ids,
                node_ids=node_table.ids,
                validate=False,
            )
            geometry._submesh_type = dfs.SubMeshType
        return geometry

    @overload
    def read(
        self,
        *,
        items: str | int | Sequence[str | int] | None = None,
        time: int | str | slice | Sequence[int] | None = None,
        elements: int | Sequence[int] | np.ndarray,
        keepdims: bool = False,
        dtype: Any = np.float32,
        error_bad_data: bool = True,
        fill_bad_data_value: float = np.nan,
    ) -> Dataset: ...

    @overload
    def read(
        self,
        *,
        items: str | int | Sequence[str | int] | None = None,
        time: int | str | slice | Sequence[int] | None = None,
        area: tuple[float, float, float, float] | Sequence[tuple[float, float]],
        keepdims: bool = False,
        dtype: Any = np.float32,
        error_bad_data: bool = True,
        fill_bad_data_value: float = np.nan,
    ) -> Dataset: ...

    @overload
    def read(
        self,
        *,
        items: str | int | Sequence[str | int] | None = None,
        time: int | str | slice | Sequence[int] | None = None,
        x: float | Sequence[float],
        y: float | Sequence[float],
        keepdims: bool = False,
        dtype: Any = np.float32,
        error_bad_data: bool = True,
        fill_bad_data_value: float = np.nan,
    ) -> Dataset: ...

    @overload
    def read(
        self,
        *,
        items: str | int | Sequence[str | int] | None = None,
        time: int | str | slice | Sequence[int] | None = None,
        keepdims: bool = False,
        dtype: Any = np.float32,
        error_bad_data: bool = True,
        fill_bad_data_value: float = np.nan,
    ) -> Dataset: ...

    def read(
        self,
        *,
        items: str | int | Sequence[str | int] | None = None,
        time: int | str | slice | Sequence[int] | None = None,
        elements: int | Sequence[int] | np.ndarray | None = None,
        area: tuple[float, float, float, float]
        | Sequence[tuple[float, float]]
        | None = None,
        x: float | Sequence[float] | None = None,
        y: float | Sequence[float] | None = None,
        keepdims: bool = False,
        dtype: Any = np.float32,
        error_bad_data: bool = True,
        fill_bad_data_value: float = np.nan,
    ) -> Dataset:
        """Read data from a dfsu file.

        Parameters
        ---------
        items: list[int] or list[str], optional
            Read only selected items, by number (0-based), or by name
        time: int, str, datetime, pd.TimeStamp, sequence, slice or pd.DatetimeIndex, optional
            Read only selected time steps, by default None (=all)
        keepdims: bool, optional
            When reading a single time step only, should the time-dimension be kept
            in the returned Dataset? by default: False
        area: bbox, polygon or shapely geometry, optional
            Read only data inside (horizontal) area given as a
            bounding box (tuple with left, lower, right, upper),
            as list of coordinates for a polygon, or as a Polygon or
            MultiPolygon with `__geo_interface__` (e.g. shapely), by default None.
            Elements are selected when their centre is inside the area or on its boundary.
        x, y: float or list[float], optional
            Read only data for elements containing the (x,y) points(s),
            by default None
        elements: list[int], optional
            Read only selected element ids, by default None
        error_bad_data: bool, optional
            raise error if data is corrupt, by default True,
        fill_bad_data_value:
            fill value for to impute corrupt data, used in conjunction with error_bad_data=False
            default np.nan
        dtype: Any, optional
            Deprecated since v3.4: the parameter will be removed in v4.0,
            data is always read as np.float32. Use `Dataset.astype()` instead.

        Returns
        -------
        Dataset
            A Dataset with data dimensions [t,elements]

        """
        if dtype != np.float32:
            if dtype not in [np.float32, np.float64]:
                raise ValueError("Invalid data type. Choose np.float32 or np.float64")
            warnings.warn(
                "dtype parameter is deprecated and will be removed in v4.0. "
                "Data is always read as np.float32, use Dataset.astype() to cast it afterwards.",
                FutureWarning,
                stacklevel=2,
            )
        single_time_selected, time_steps = _valid_timesteps(self._time_axis, time)

        _validate_elements_and_geometry_sel(elements, area=area, x=x, y=y)
        if area is not None:
            elements = self.geometry._elements_in_area(area)

        if (x is not None) or (y is not None):
            elements = self.geometry.find_index(x=x, y=y)

        if elements is None:
            geometry = self.geometry
            n_elems = geometry.n_elements
        else:
            elements = [elements] if np.isscalar(elements) else list(elements)  # type: ignore
            n_elems = len(elements)
            geometry = self.geometry.elements_to_geometry(elements)

        item_numbers = _valid_item_numbers([item.name for item in self.items], items)
        n_items = len(item_numbers)

        t_rel = np.zeros(len(time_steps))

        n_steps = len(time_steps)
        shape: tuple[int, ...] = (
            (n_elems,)
            if (single_time_selected and not keepdims)
            else (n_steps, n_elems)
        )
        data_list: list[np.ndarray] = [
            np.ndarray(shape=shape, dtype=dtype) for _ in range(n_items)
        ]

        def store(i: int, item: int, d: np.ndarray, t: float) -> None:
            t_rel[i] = t

            if elements is not None:
                d = d[elements]

            if single_time_selected and not keepdims:
                data_list[item] = d
            else:
                data_list[item][i] = d

        _read_item_time_steps(
            open_file=lambda: DfsuFile.Open(self._filename),
            filename=self._filename,
            item_numbers=item_numbers,
            time_steps=time_steps,
            time_axis=self._time_axis,
            deletevalue=self.deletevalue,
            store=store,
            error_bad_data=error_bad_data,
            fill_bad_data_value=fill_bad_data_value,
        )

        if elements is not None and len(elements) == 1:
            # squeeze point data
            data_list = [np.squeeze(d, axis=-1) for d in data_list]

        time = pd.to_datetime(t_rel, unit="s", origin=self.start_time)
        item_infos = _select_items(self.items, item_numbers)

        return Dataset.from_numpy(
            data_list,
            time=time,
            items=item_infos,
            geometry=geometry,
            title=self.title,
            dt=self.timestep,
        )

    def append(self, ds: Dataset, validate: bool = True) -> None:
        """Append data to an existing dfsu file.

        Parameters
        ----------
        ds: Dataset
            Dataset to be appended
        validate: bool, optional
            Validate that the items and geometry match, by default True

        """
        if validate:
            if ds.geometry != self.geometry:
                raise ValueError("The geometry of the dataset to append does not match")

            for item_s, item_o in zip(ds.items, self.items):
                if item_s != item_o:
                    raise ValueError(
                        f"Item in dataset {item_s.name} does not match {item_o.name}"
                    )

        with _opened(
            DfsFileFactory.DfsuFileOpenAppend(str(self._filename), parameters=None)
        ) as dfs:
            write_dfsu_data(dfs=dfs, ds=ds, is_layered=False)
        info = _get_dfsu_info(self._filename)
        self._n_timesteps = info.n_timesteps
        self._time_axis = info.time_axis

    @deprecated(
        "Dfsu.get_overset_grid() is deprecated and will be removed in MIKE IO 4.0. "
        "Use dfs.geometry.get_overset_grid() instead.",
        category=FutureWarning,
    )
    def get_overset_grid(
        self,
        dx: float | None = None,
        dy: float | None = None,
        nx: int | None = None,
        ny: int | None = None,
        buffer: float = 0.0,
    ) -> Grid2D:
        """get a 2d grid that covers the domain by specifying spacing or shape.

        Parameters
        ----------
        dx : float, optional
            grid resolution in x-direction (or in x- and y-direction)
        dy : float, optional
            grid resolution in y-direction
        nx : int, optional
            number of points in x-direction,
            by default None (the value will be inferred)
        ny : int, optional
            number of points in y-direction,
            by default None (the value will be inferred)
        buffer : float, optional
            positive to make the area larger, default=0
            can be set to a small negative value to avoid NaN
            values all around the domain.

        Returns
        -------
        <mikeio.Grid2D>
            2d grid

        Notes
        -----
        Deprecated, will be removed in MIKE IO 4.0. Use
        `dfs.geometry.get_overset_grid()` instead.

        """
        nc = self.geometry.geometry2d.node_coordinates
        bbox = xy_to_bbox(nc, buffer=buffer)
        return Grid2D(
            bbox=bbox,
            dx=dx,
            dy=dy,
            nx=nx,
            ny=ny,
            projection=self.geometry.projection_string,
        )

    def extract_track(
        self,
        track: str | Path | Dataset | pd.DataFrame,
        items: int | str | Sequence[int | str] | None = None,
        method: Literal["nearest", "inverse_distance"] = "nearest",
        dtype: Any = np.float32,
    ) -> Dataset:
        """Extract track data from a dfsu file.

        Parameters
        ---------
        track: pandas.DataFrame
            with DatetimeIndex and (x, y) of track points as first two columns
            x,y coordinates must be in same coordinate system as dfsu
        items: list[int] or list[str], optional
            Extract only selected items, by number (0-based), or by name
        method: str, optional
            Spatial interpolation method ('nearest' or 'inverse_distance')
            default='nearest'
        dtype: Any, optional
            Data type to read, by default np.float32

        Returns
        -------
        Dataset
            A dataset with data dimension t
            The first two items will be x- and y- coordinates of track

        Examples
        --------
        ```{python}
        import mikeio

        ds = (
            mikeio.open("../data/NorthSea_HD_and_windspeed.dfsu")
                  .extract_track("../data/altimetry_NorthSea_20171027.csv")
            )
        ds
        ```

        """
        item_numbers = _valid_item_numbers([item.name for item in self.items], items)
        items = _select_items(self.items, item_numbers)
        _, time_steps = _valid_timesteps(self._time_axis, time_steps=None)

        with _opened(DfsuFile.Open(self._filename)) as dfs:
            # One handle for the whole extraction; opening per read dominates
            # the runtime otherwise.

            def read_item_time_step(item: int, step: int) -> tuple[np.ndarray, float]:
                itemdata = dfs.ReadItemTimeStep(item + 1, step)
                return itemdata.Data, itemdata.Time

            res = _extract_track(
                deletevalue=self.deletevalue,
                start_time=self.start_time,
                end_time=self.end_time,
                timestep=self.timestep,
                geometry=self.geometry,
                n_elements=self.geometry.n_elements,
                track=track,
                items=deepcopy(items),
                time_steps=time_steps,
                item_numbers=item_numbers,
                method=method,
                dtype=dtype,
                data_read_func=read_item_time_step,
            )
        return res
