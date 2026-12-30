"""Tests of the docstrings themselves.

[CONTRIBUTING.md → Docstrings](../CONTRIBUTING.md#docstrings) is the style. The API
reference is generated from these docstrings, and Quarto executes every `{python}`
block when it renders, so an example that is wrong fails the docs build.

Quarto runs all the blocks on a page in one session, though, so a docstring may use a
name that another docstring on the same page defined, and still pass. These tests
check what the docs build cannot: that each docstring's examples run on their own, in
a fresh namespace, and that every documented parameter exists in the signature.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import io
import logging
import os
import pkgutil
import shutil
import traceback
from pathlib import Path
from typing import Any

import griffe
import matplotlib
import mikeio
import pytest
from griffe import Parser
from mikeio import generic

matplotlib.use("Agg")

TESTDATA = Path(__file__).parent / "testdata"

# ```{python} fenced blocks, which Quarto executes when it renders the API reference.
BLOCK = __import__("re").compile(r"```\{python\}\n(.*?)```", __import__("re").DOTALL)


def public_classes() -> list[type]:
    modules = [mikeio]
    for module_info in pkgutil.walk_packages(mikeio.__path__, "mikeio."):
        modules.append(importlib.import_module(module_info.name))

    classes = []
    for module in modules:
        for name, obj in vars(module).items():
            if name.startswith("_") or not inspect.isclass(obj):
                continue
            if not obj.__module__.startswith("mikeio"):
                continue
            if obj not in classes:
                classes.append(obj)
    return classes


def public_objects() -> dict[str, Any]:
    """Every public class, function, method and property, keyed by dotted path."""
    found: dict[str, Any] = {}
    for module_info in pkgutil.walk_packages(mikeio.__path__, "mikeio."):
        module = importlib.import_module(module_info.name)
        for name, obj in vars(module).items():
            if name.startswith("_"):
                continue
            if inspect.isclass(obj) or inspect.isfunction(obj):
                if not getattr(obj, "__module__", "").startswith("mikeio"):
                    continue
                found[f"{obj.__module__}.{obj.__qualname__}"] = obj
            if inspect.isclass(obj):
                for member_name, member in vars(obj).items():
                    if member_name.startswith("_"):
                        continue
                    member_obj = member.fget if isinstance(member, property) else member
                    if callable(member_obj) and getattr(
                        member_obj, "__module__", ""
                    ).startswith("mikeio"):
                        key = f"{obj.__module__}.{obj.__qualname__}.{member_name}"
                        found[key] = member_obj
    return found


def undocumented_members(cls: type) -> list[str]:
    missing = []
    for name, member in vars(cls).items():
        if name.startswith("_"):
            continue
        obj: Any = member.fget if isinstance(member, property) else member
        if not (callable(obj) or isinstance(member, property)):
            continue
        if not (getattr(obj, "__doc__", None) or "").strip():
            missing.append(name)
    return missing


def test_public_classes_have_docstrings() -> None:
    undocumented = [
        f"{cls.__module__}.{cls.__qualname__}"
        for cls in public_classes()
        if not (cls.__doc__ or "").strip()
    ]
    assert undocumented == []


def test_public_methods_and_properties_have_docstrings() -> None:
    undocumented = [
        f"{cls.__module__}.{cls.__qualname__}.{name}"
        for cls in public_classes()
        for name in undocumented_members(cls)
    ]
    assert undocumented == []


def test_public_functions_have_docstrings() -> None:
    undocumented = [
        f"{module.__name__}.{name}"
        for module in (mikeio, generic)
        for name, obj in vars(module).items()
        if not name.startswith("_")
        and inspect.isfunction(obj)
        and obj.__module__.startswith("mikeio")
        and not (obj.__doc__ or "").strip()
    ]
    assert undocumented == []


def example_blocks(doc: str) -> list[str]:
    return BLOCK.findall(doc)


@pytest.fixture(scope="session")
def example_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A directory whose `data` holds the test files, so `../data/…` resolves.

    Quarto runs the examples from `docs/api/`, next to the `docs/data` symlink; this is
    the same layout. Windows without symlink privilege gets a copy, once per session.
    """
    root = tmp_path_factory.mktemp("examples")
    data = root / "data"
    try:
        data.symlink_to(TESTDATA)
    except OSError:
        shutil.copytree(TESTDATA, data)
    return root


def run_examples(blocks: list[str], name: str, work: Path) -> None:
    """Run a docstring's example blocks in order, in one fresh namespace."""
    work.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(work)
    try:
        namespace: dict[str, Any] = {"__name__": "__docstring__"}
        for block in blocks:
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(block, name, "exec"), namespace)  # noqa: S102
    finally:
        os.chdir(cwd)


# One docstring per page-order dependency: each uses `mikeio` or a geometry that a
# sibling docstring on the same API page defines. Fix the docstring and delete the
# entry in the same pull request.
DO_NOT_RUN_ALONE = {
    "mikeio._time.DateTimeSelector.isel",
    "mikeio.dataset._data_plot.DataArrayPlotterFM.contour",
    "mikeio.dataset._data_plot.DataArrayPlotterFM.contourf",
    "mikeio.dataset._data_plot.DataArrayPlotterFM.mesh",
    "mikeio.dataset._data_plot.DataArrayPlotterFM.outline",
    "mikeio.dataset._data_plot.DataArrayPlotterFM.pcolormesh",
    "mikeio.dataset._data_plot.DataArrayPlotterGrid2D.contour",
    "mikeio.dataset._data_plot.DataArrayPlotterGrid2D.contourf",
    "mikeio.dataset._data_plot.DataArrayPlotterGrid2D.pcolormesh",
    "mikeio.dataset._dataarray.DataArray.concat",
    "mikeio.dataset._dataarray.DataArray.interp_na",
    "mikeio.dataset._dataarray.DataArray.isel",
    "mikeio.dataset._dataarray.DataArray.sel",
    "mikeio.dataset._dataset.Dataset.interp_time",
    "mikeio.pfs._pfssection.PfsSection.to_dataframe",
    "mikeio.spatial._FM_geometry.GeometryFMPlotter.boundary_nodes",
    "mikeio.spatial._FM_geometry.GeometryFMPlotter.contour",
    "mikeio.spatial._FM_geometry.GeometryFMPlotter.contourf",
    "mikeio.spatial._FM_geometry.GeometryFMPlotter.mesh",
    "mikeio.spatial._FM_geometry.GeometryFMPlotter.outline",
    "mikeio.spatial._grid_geometry.Grid2DPlotter.outline",
}

# Its example cannot run on a host without AVX2: polars crashes the interpreter.
# The docs build runs it in CI.
NOT_RUN = {"mikeio.dataset._dataset.from_polars"}


def test_docstring_examples_run_on_their_own(example_root: Path) -> None:
    failures: dict[str, str] = {}
    with_blocks = 0
    for key, obj in sorted(public_objects().items()):
        blocks = example_blocks(inspect.getdoc(obj) or "")
        if not blocks:
            continue
        with_blocks += 1
        if key in NOT_RUN:
            continue
        try:
            run_examples(blocks, key, example_root / key.replace(".", "_"))
        except Exception:
            failures[key] = traceback.format_exc().strip().splitlines()[-1]
        finally:
            if "matplotlib.pyplot" in __import__("sys").modules:
                matplotlib.pyplot.close("all")  # type: ignore[attr-defined]

    # Guards against the object walk finding nothing and the test passing vacuously.
    assert with_blocks >= 55, f"only {with_blocks} docstrings with examples found"
    assert set(failures) == DO_NOT_RUN_ALONE, {
        "now broken": sorted(set(failures) - DO_NOT_RUN_ALONE),
        "now fixed, delete from DO_NOT_RUN_ALONE": sorted(
            DO_NOT_RUN_ALONE - set(failures)
        ),
        "messages": failures,
    }


def griffe_problems() -> dict[str, list[str]]:
    """Documented parameters that the signature does not have, or that lack types.

    griffe reports these against `<file>:<line>`, which moves whenever the file is
    edited, so compare per object instead.
    """
    messages: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            messages.append(record.getMessage().rsplit(": ", 1)[-1])

    logger = logging.getLogger("griffe")
    logger.setLevel(logging.WARNING)
    handler = Capture()
    logger.addHandler(handler)

    problems: dict[str, list[str]] = {}
    module = griffe.load(
        "mikeio",
        docstring_parser=Parser.numpy,
        resolve_aliases=False,
        resolve_external=False,
    )

    def walk(obj: Any) -> None:
        docstring = getattr(obj, "docstring", None)
        if docstring is not None:
            messages.clear()
            docstring.parse()
            if messages:
                problems[str(obj.path)] = sorted(messages)
        for member in getattr(obj, "members", {}).values():
            if member.is_alias:
                continue
            walk(member)

    walk(module)
    logger.removeHandler(handler)
    return problems


# Parameters that arrive through **kwargs, or are not annotated. Item 4 of
# roadmap/ai-agent-documentation.md moves each into the **kwargs entry.
KNOWN_PARAMETER_PROBLEMS = {
    "mikeio.dataset._data_plot.DataArrayPlotter.__call__": [
        "No types or annotations for parameters ['title']",
        "Parameter 'title' does not appear in the function signature",
    ],
    "mikeio.dataset._dataarray.DataArray.interp": [
        "Parameter 'interpolant' does not appear in the function signature",
        "Parameter 'n_nearest' does not appear in the function signature",
    ],
    "mikeio.dataset._dataset.Dataset.interp": [
        "Parameter 'n_nearest' does not appear in the function signature",
    ],
    "mikeio.generic.DerivedItem": [
        "No types or annotations for parameters ['item']",
        "Parameter 'item' does not appear in the function signature",
    ],
    "mikeio.read": [
        "No types or annotations for parameters ['area']",
        "No types or annotations for parameters ['layers']",
        "No types or annotations for parameters ['x', 'y', 'z']",
        "Parameter 'area' does not appear in the function signature",
        "Parameter 'layers' does not appear in the function signature",
        "Parameter 'x' does not appear in the function signature",
        "Parameter 'y' does not appear in the function signature",
        "Parameter 'z' does not appear in the function signature",
    ],
}


def test_documented_parameters_exist_in_the_signature() -> None:
    assert griffe_problems() == KNOWN_PARAMETER_PROBLEMS
