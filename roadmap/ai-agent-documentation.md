# Making MIKE IO excellent for AI agents: API and docstrings

An execution plan. Not a product-roadmap feature: this file sits outside `roadmap/features/`
on purpose, so it does not appear in the generated public roadmap.

Rewritten 2026-12-21. The first version (#995) centred on a hand-written `AGENTS.md` shipped
in the wheel, justified by an agent eval. This version drops both and works through the
mechanisms Python already has. *Why the plan changed*, at the end, records the reasoning.

## Goal

An AI agent asked to write a MIKE IO script for advisory work (Claude Code, Codex, Cursor,
Copilot, a chat session) should produce code that **runs correctly on the first attempt and
is idiomatic**, without the user pasting documentation into the prompt. Everything that gets
it there helps a human writing the same script.

## Principle: standard mechanisms only

An agent or a human gets MIKE IO right in one of three ways, in order of preference:

1. **The first guess is right**, because the API follows xarray, pandas and the rest of MIKE
   IO. Nothing has to be read.
2. **What they read while working tells them**: the signature, the type hints, `help()`, the
   docstring, the API reference.
3. **The error tells them**: an exception or warning that names the fix.

Every work item improves one of these. Nothing in this plan is written only for agents: no
`AGENTS.md` in the wheel, no `llms-full.txt`, no MCP server. Because every change is good
documentation or good API for a human too, none needs agent-specific evidence to justify it.

## Where the problems come from

No eval harness. The evidence is cheaper and already at hand:

- **Writing the examples.** An executable example has to be true, and writing one finds what
  is hard to explain. Writing the model docstring in [CONTRIBUTING.md](../CONTRIBUTING.md#docstrings)
  found that `Dataset.isel` documents a `layer` argument that no geometry supports, and
  selects along only one dimension per call.
- **Real use**: agents and people tripping over the API in day-to-day work, and GitHub issues.
- **A spot check** with a headless agent in a scratch directory, when one specific question
  needs an answer. A one-off, not maintained infrastructure.

## Decisions already made

Do not re-litigate these while executing:

| Decision | Choice |
|---|---|
| Audience | Agents writing user scripts, and the humans doing the same |
| Channels | Python's own: API design, type hints, docstrings, exceptions and warnings, the public docs site. Nothing agent-only |
| Docstring style | [CONTRIBUTING.md → Docstrings](../CONTRIBUTING.md#docstrings) is the one statement of it; this plan doesn't repeat it |
| Docstring examples | Executable ```` ```{python} ```` blocks, run by Quarto when it renders the API reference, so the page shows real output and a failing example fails the build. Not `>>>` doctests |
| Types | In annotations only. Docstrings don't repeat them; where the two disagree, find out which is true and fix the annotation |
| Where API fixes land | In the 4.0 plan (3.7.0 warns, 4.0.0 changes), not in documentation that works around them |
| Evidence | No eval harness. Problems come from writing examples, real use, issues and one-off spot checks |

## Current state (2026-12-21)

Measured on `main` at 438a4073. The survey scripts were one-offs; the numbers are what the
work items start from.

| What | Count |
|---|---|
| Public functions, methods and classes in `src/mikeio` | 621, of which 73 have no docstring |
| Docstrings with executable ```` ```{python} ```` examples | 55 |
| …of which fail when run on their own, in a fresh session | 21 (they rely on `import mikeio` or a variable such as `g` from another docstring on the same page) |
| Docstrings with `>>>` examples | 21, in 10 files; nothing runs them, and 17 of the 21 fail under `pytest --doctest-modules` |
| Parameter entries with a type in the docstring | about 400: 173 as `name : type`, 234 as `name: type` |
| …with "optional" on the parameter line | 311 |
| "by default" in docstrings | 168 |
| griffe warnings when parsing all docstrings | 15: 10 parameters not in the signature, 5 without type |
| ruff findings under `convention = "numpy"` | 101, 59 auto-fixable |
| Lines with reStructuredText double backticks | 197 |

Effects visible in the API reference:

- **Types render two ways.** For `name : type`, the parameter table shows the docstring's
  prose type (`Dataset.sel` `layers`: "int or str or list"). For `name: type` it shows the annotation
  (`mikeio.read`: `str | int | Sequence[str | int] | None`).
- **Docstring and annotation disagree.** `mikeio.read` documents `time` as accepting a
  datetime; the annotation doesn't allow one. `Dataset.sel` annotates `time` as `Any`.
  `Dataset.isel` described `element` as "Bounding box of coordinates", copied from elsewhere.
- **Parameters that aren't in the signature render as required.** `mikeio.read` documents
  `x`, `y`, `z`, `area` and `layers`, which arrive through `**kwargs`; the table shows them as
  required with no type.
- **Examples depend on page order.** Quarto runs every example on a page in one session, so
  a docstring that uses `g` defined by another passes the build but fails for a reader who
  copies it from `help()`.
- **The package docstring** in `src/mikeio/__init__.py` has a paragraph addressed to "AI
  coding assistants". Its advice applies to every reader.

Examples coverage on the most-used API: top-level functions 3 of 4 (`read_pfs` has none);
`mikeio.generic` 5 of 11; `Dataset` methods 10 of 36; `DataArray` methods 8 of 33.

---

# Work items

Ordered. Each has a concrete acceptance check. Work on a branch and open a PR; never commit
to `main`.

| # | Item | Issue |
|---|---|---|
| 1 | Rebuild docs on PRs that change only `src/mikeio` | [#996](https://github.com/DHI/mikeio/issues/996), done with this plan |
| 2 | Add frontmatter descriptions to the docs pages | [#997](https://github.com/DHI/mikeio/issues/997) |
| 3 | Check the docstring style automatically | new |
| 4 | Bring existing docstrings to the style | new |
| 5 | Write the missing examples | new |
| 6 | Route API traps into 4.0 | new |
| 7 | Make errors name the fix | new |

Issues #998–#1006 (the eval harness, its baseline, `AGENTS.md`, its length budget, its tests,
shipping it in the wheel, serving it and `llms-full.txt` from the site, the re-run, and the
eval's release-checklist step) are superseded by this plan.

### 1. Rebuild docs on PRs that change only `src/mikeio`

Add `src/mikeio/**` to the `pull_request` `paths` in `.github/workflows/docs.yml`, matching
the push trigger. Docstring examples and the user guide both run in the docs build; today a
source-only PR that breaks one is found only after merge.

**Acceptance.** A PR touching only a file under `src/mikeio/` triggers the Documentation
workflow. Done in the PR that rewrote this plan, which also changed `src/mikeio/dataset/_dataset.py`.

### 2. Add frontmatter descriptions to the docs pages

`docs/generate_llms_txt.py` emits each page's `description:` frontmatter into `llms.txt`, and
Quarto puts it in the page's `<meta name="description">`, which search engines use too. Eight
pages have one. Add a one-line description that says what the page covers and when it is the
right page to the rest:

```
docs/examples/index.qmd
docs/examples/dfs0/index.qmd
docs/examples/dfs2/index.qmd
docs/examples/dfsu/index.qmd
docs/user-guide/dataarray.qmd
docs/user-guide/dataset.qmd
docs/user-guide/design.qmd
docs/user-guide/dfs0.qmd
docs/user-guide/dfs1.qmd
docs/user-guide/dfs2.qmd
docs/user-guide/dfs3.qmd
docs/user-guide/dfsu.qmd
docs/user-guide/dfsu-spectral.qmd
docs/user-guide/eum.qmd
docs/user-guide/generic.qmd
docs/user-guide/getting-started.qmd
docs/user-guide/mesh.qmd
docs/user-guide/scripts.qmd
docs/user-guide/statistics.qmd
```

**Acceptance.** `just docs` succeeds and every non-API entry in `docs/_site/llms.txt` has a
description.

### 3. Check the docstring style automatically

Four checks, all deterministic and in the normal CI run. Each starts with the code as it is
and is tightened as item 4 progresses, so CI stays green.

- **Structure: ruff.** Add `convention = "numpy"` under `[tool.ruff.lint.pydocstyle]` and
  select `D`. Fix the 59 auto-fixable findings with `ruff check --fix`; fix the other 42 by
  hand, or ignore a rule per file until item 4 reaches that file.
- **Examples: `tests/test_docstrings.py`.** For each docstring with ```` ```{python} ````
  blocks, run its blocks in order in a fresh namespace, in a temporary working directory,
  with `../data/` resolved to `tests/testdata/` (`docs/api/`, where Quarto runs them, is
  generated and doesn't exist in CI). This checks what the docs build can't: that a docstring's
  examples run on their own. All 55 take 2.3 s. Start with the 21 that fail today listed as
  expected failures, and remove each as item 4 fixes it. The test also fails on any `>>>` in a
  docstring outside that list.
- **Parameters: griffe.** In the same test file, load `mikeio` with griffe's numpy parser and
  fail on any warning, so every documented parameter exists in the signature. Start with the
  15 current warnings as expected. griffe is already installed through quartodoc; add it to
  the `test` dependency group, since `full_test.yml` installs `--group test --no-dev`.
- **Links: the same test file.** Every `mikeio.*` target in a `See Also` section, or in an
  interlink anywhere in a docstring, resolves to an object in the installed package, so a
  rename that leaves a dead link fails CI.

**Acceptance.** `just lint` and `just test` run all four checks; breaking a docstring
example, adding a parameter to a docstring that isn't in the signature, misspelling a section
name, or linking to a name that doesn't exist each fails CI.

### 4. Bring existing docstrings to the style

`Dataset.isel` is done: it is the model docstring in CONTRIBUTING.md. The rest, one PR per
subpackage, most-used first: `dataset/` and `mikeio/__init__.py`, then `dfs/`, `dfsu/`,
`spatial/`, `eum/`, `pfs/`, and `generic.py` with the rest. In each:

- Convert `>>>` examples to ```` ```{python} ```` blocks that run on their own, with real
  files from `tests/testdata/` through `../data/`.
- Make every docstring's examples self-contained (the 21 above).
- Remove types, "optional" and "by default" from parameter entries. Where the docstring type
  says something the annotation doesn't, either fix the annotation or say it in words in the
  description. Fix the known disagreements: `mikeio.read` `time`, `Dataset.sel` `time`.
- Move parameters that arrive through `**kwargs` into the `**kwargs` entry (`mikeio.read`,
  and the other griffe warnings).
- Single backticks for code, interlinks for references, section names and order as in
  CONTRIBUTING.md.
- Turn the bare names in the 35 existing `See Also` sections (such as `isel`) into
  interlinks, and give the most-used functions entries of the kinds CONTRIBUTING.md lists,
  including the xarray or pandas equivalent where MIKE IO follows one.
- In `src/mikeio/__init__.py`, replace the paragraph addressed to "AI coding assistants" with
  the same advice addressed to every reader.
- Give each public subpackage a docstring that says what it holds and where to start:
  `dataset`, `dfs`, `dfsu`, `spatial`, `eum` and `pfs` have none, so `help(mikeio.dfsu)` says
  nothing (ruff D104, part of item 3's findings).

Remove each fixed docstring from item 3's expected-failure lists in the same PR.

**Acceptance.** Item 3's expected-failure lists are empty and the per-file ruff ignores are
gone.

### 5. Write the missing examples

Every public function and method has an `Examples` section (CONTRIBUTING.md). Start with the
26 `Dataset` and 25 `DataArray` methods without one, and `read_pfs`. Then `Dfs0`–`Dfs3`,
`Dfsu*`, `Mesh` and the geometry classes; `mikeio.generic` last.

When writing an example shows that a function is hard to use correctly, record it for item 6
rather than explaining around it.

**Acceptance.** Every public function and method on `mikeio`, `Dataset` and `DataArray` has an
example that runs on its own.

### 6. Route API traps into 4.0

Collect what items 4 and 5, real use and issues turn up where the API surprises: a guess based
on xarray or pandas that is wrong, or a rule that can't be stated simply. For each, decide
whether MIKE IO should change. Add those that should to the 4.0 plan
([`features/mikeio-4.md`](features/mikeio-4.md) and
[`docs/release-4.0.qmd`](../docs/release-4.0.qmd)), so 3.7.0 warns and 4.0.0 changes them.
Where MIKE IO deliberately differs, say why in the function's docstring.

First entries, all from `Dataset.isel` and `DataArray.isel`:

- `layer` is accepted but no geometry has a layer dimension, so it always raises. Deprecate it;
  layers are selected with `sel(layers=...)`.
- One dimension per call: `ds.isel(time=0, element=[1, 2])` raises `NotImplementedError`,
  where xarray selects both.
- The positional `idx` with `axis` has no xarray counterpart; the code already carries
  `# TODO deprecate idx, axis to prefer x= instead`.

**Acceptance.** Every trap found is in the 4.0 plan or explained in the docstring.

### 7. Make errors name the fix

When an error leaves the caller without direction, change it to name the right call: the item
names that exist when an item isn't found, the valid values when a keyword gets a wrong one,
the replacement in every deprecation warning. Use the standard exception types (`KeyError`,
`ValueError`, `TypeError`) or subclasses of them from `mikeio.exceptions`, so `except` clauses
written for the standard types keep working. Driven by real cases, like item 6.

**Acceptance.** Each changed message has a test that checks it.

---

## Dependency order

```
1, 2         independent, ship any time
3 ─→ 4 ─→ 5  the checks first, then the migration they measure, then new examples
4, 5 ─→ 6    writing the docs finds the traps
7            independent, driven by real cases
```

## Why the plan changed

The first version made a hand-written `AGENTS.md` in the wheel its main channel. It claimed
that agents "that sweep a project tree or a virtualenv recognise the filename without being
told". Agents load `AGENTS.md` (or `CLAUDE.md`) from the repository they are working in; none
is known to load one from an installed dependency, and the plan never tested the claim.

Every property the plan gave `AGENTS.md` (always installed, version-matched, available
offline, guarded by tests) docstrings already have, for every public function, and agents
reach them the same way humans do. A guessable API needs no reading at all, and 4.0 is the
chance to fix where MIKE IO's can't be guessed.

The eval existed to justify content written only for agents. Without that content, every
change is justified as documentation or API for anyone, and the eval's cost (a maintained
harness, a judge model, non-deterministic scorecards whose models change every few months) no
longer buys anything the cheaper sources above don't.
