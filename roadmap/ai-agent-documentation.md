# Making MIKE IO excellent for AI agents: API and docstrings

An execution plan. Not a product-roadmap feature: this file sits outside `roadmap/features/`
on purpose, so it does not appear in the generated public roadmap.

Rewritten 2026-12-30, for the third time. The first version (#995) made a hand-written
`AGENTS.md` shipped in the wheel its main channel, justified by an agent eval. The second
dropped both and worked through the mechanisms Python already has, but kept seven items and
two habits that did not survive scrutiny: it treated `llms.txt` as a channel, and it used
`>>>` examples as the thing to migrate away from. Both are gone. *Why the plan changed*, at
the end, records the reasoning; this version is deliberately small.

## Goal

An AI agent asked to write a MIKE IO script for advisory work (Claude Code, Codex, Cursor,
Copilot, a chat session) should produce code that **runs correctly on the first attempt and
is idiomatic**, without the user pasting documentation into the prompt. Everything that gets
it there helps a human writing the same script.

## Principle: standard mechanisms only

A reader gets MIKE IO right in one of three ways, in order of preference:

1. **The first guess is right**, because the API follows xarray, pandas and the rest of MIKE
   IO. Nothing has to be read.
2. **What they read while working tells them**: the signature, the type hints, `help()`, the
   docstring, the API reference, the user guide.
3. **The error tells them**: an exception or warning that names the fix.

Every work item improves one of those. The channels are Python's own, and the guide; nothing
is written only for agents. An artifact that names no reader does not get built, and additions
are challenged as hard as removals.

## Decisions

| Decision | Choice |
|---|---|
| Audience | Agents writing user scripts, and the humans doing the same |
| Channels | API design, type hints, docstrings, the generated API reference, the user guide, exceptions and warnings |
| Docstring style | [CONTRIBUTING.md → Docstrings](../CONTRIBUTING.md#docstrings) is the one statement of it; this plan doesn't repeat it |
| Examples | ` ```{python} ` blocks. Quarto executes them when it renders, so a wrong example fails the docs build |
| Example isolation | `tests/test_docstrings.py` runs each docstring's blocks on its own, because Quarto runs a page in one session and hides page-order dependencies |
| Types | In annotations only. Where the docstring and the annotation disagree, find out which is true and fix the annotation |
| Where API fixes land | In the 4.0 plan (3.7.0 warns, 4.0.0 changes), not in documentation that works around them |
| Evidence | No eval harness. Problems come from writing examples, real use, issues and one-off spot checks |

`llms.txt` was considered and removed: see *Why the plan changed*.

## Done, in the PR that rewrote this plan

- **Docs build on source changes.** `src/mikeio/**` is in the `pull_request` paths of
  `.github/workflows/docs.yml`, so a PR that only changes a docstring still renders it.
- **`llms.txt` removed**, with its generator, the `<link rel="alternate">` in every page head,
  the build step and the README pointer.
- **Two checks in `tests/test_docstrings.py`**: each docstring's examples run on their own in
  a fresh namespace (21 of 55 fail today, recorded), and every documented parameter exists in
  the signature (13 problems in 4 objects, recorded). Both assert equality with the recorded
  lists, so fixing one forces the entry out.
- **`pydocstyle.convention = "numpy"`**, naming the section styles the style guide describes.
- **`Dataset.isel` corrected**: `x` and `y` can be selected together only when `x` keeps its
  dimension, because they are applied in sequence.
- **`DerivedItem`'s example repaired**: its code fence was never closed, so Quarto never ran
  it, and it called a constructor that does not exist. Its parameter list now matches `__init__`.

## Starting point (measured 2026-12-30)

| What | Count |
|---|---|
| Public functions, methods and classes in `src/mikeio` | 621, of which 73 have no docstring (58 distinct names; overloads and properties repeat) |
| Docstrings with ` ```{python} ` examples | 55 |
| …of which fail when run on their own | 21: 15 lack `import mikeio`, 5 use a `g` that a sibling docstring defines, 1 uses `DateTimeSelector` |
| Docstrings with `>>>` examples | 21, in 10 files; `--doctest-modules` collects them and 17 fail |
| Parameter entries repeating their type | 480 of 536 |
| …with "optional" on the parameter line | 303 |
| "by default" in docstrings | 169 |
| ruff findings under `select = ["D"]` and the numpy convention | 100 in 32 files, 54 auto-fixable |
| griffe parameter problems | 15 in 5 objects: 10 parameters not in the signature, 5 without types |
| `Dataset` / `DataArray` public methods without an `Examples` section | 28 of 39, 25 of 34 |
| Docs pages | 32 tracked, 20 in the sidebar; every one reachable by link |
| Automated link checks | none since #1102 removed the crawler |

---

# Work items

Five, each one pull request or less. Work on a branch; never commit to `main`.

### 1. Finish the docstrings we already have

The 21 docstrings in `DO_NOT_RUN_ALONE` and the 13 entries in `KNOWN_PARAMETER_PROBLEMS`.
Fifteen need `import mikeio`, five need the line that defines their geometry, one names
`DateTimeSelector` without importing it. The parameters that arrive through `**kwargs` move
into the `**kwargs` entry — `mikeio.read`'s `x`, `y`, `z`, `area` and `layers` are 8 of the 13.
`mikeio.read`'s `time` mentions a datetime the annotation does not allow, and `Dataset.sel`
annotates `time` as `Any`; correct both.

**Acceptance.** `DO_NOT_RUN_ALONE` and `KNOWN_PARAMETER_PROBLEMS` are empty, and the
annotation and the docstring agree on `read` and `sel`.

### 2. Write examples for the symbols scripts use

Measured over `docs/**/*.qmd` and `tests/**/*.py`, in order of use: `read`, `to_numpy`,
`isel`, `sel`, `to_dfs`, `from_numpy`, `to_dataframe`, `from_pandas`, `read_pfs`,
`interp_like`, `extract_track`, `interp_time`, `to_xarray`, `open`. One example each, runnable
alone, on `Dataset` and `DataArray` wherever both have the method.

The nine reducers per class (`mean`, `max`, `std`, …) are pass-throughs to pandas and xarray:
one example on `Dataset.mean` and one on `DataArray.mean`, and the rest point at them.

**Acceptance.** Each of the 14 has an `Examples` section wherever it exists, that runs on its
own; `read_pfs`, `Dataset.to_xarray` and `DataArray.to_xarray` currently have no `Parameters`
section at all.

### 3. Enable the rest of `D`, one file at a time

`select = ["D"]` alongside the numpy convention reports 100 findings in 32 files. Apply the 54
auto-fixes, add `"D"` to `select`, and freeze what remains in `per-file-ignores` — one entry
per file — then delete an entry as that file is fixed. `select` gains `"D"`; it does not
become `["D"]`, which would narrow the whole lint set to docstrings.

**Acceptance.** `just lint` is green with `"D"` selected, and each pull request deletes the
`per-file-ignores` entry for the file it fixed.

### 4. Route the API traps into 4.0

Collected so far, all on `isel`:

- `isel(layer=...)` always raises, because no geometry has a `layer` dimension; layers are
  selected with `sel(layers=...)`. The error for `isel(layers=...)` says *"Did you mean
  'layer'?"*, pointing at the argument that never works.
- `isel` selects along one dimension per call; xarray selects several.

A trap is only in 4.0 if a released 3.x version has already warned about it, so the mechanism
is a deprecation warning in 3.7.0, added to [`features/mikeio-4.md`](features/mikeio-4.md) and
to [`docs/release-4.0.qmd`](../docs/release-4.0.qmd) together. Listing a trap in the release
notes without the warning breaks that page's own rule.

**Acceptance.** Each trap has a 3.7.0 warning naming the replacement, a test, and a row in
both 4.0 documents.

### 5. Make errors name the fix

The `isel(layers=...)` message above is the first: name the argument that works, or say that
layers are selected with `sel`. Then the cases that real use turns up: the item names that
exist when one is not found, the valid values when a keyword gets a wrong one. Standard
exception types, or subclasses from `mikeio.exceptions`, so existing `except` clauses keep
working.

**Acceptance.** Each changed message has a test that asserts it.

## Order

```
1 ─→ 2 ─→ 3     finish what exists, then add, then tighten the lint over it
4, 5            independent; 4 needs a 3.7.0 release to warn
```

## Not planned

- Migrating all 621 public docstrings to the style. Item 3's ratchet reaches them as files are
  touched; a big-bang rewrite changes nothing a reader can see and conflicts with every open
  PR.
- An `Examples` section on every public method. 17 of `Dataset`'s and 11 of `DataArray`'s
  public members are properties; their example would be `da.name`.
- Package docstrings for the six subpackages that lack one. They arrive with item 3, as
  `D104` findings for the files it reaches.
- Restoring the site's link crawl. #1102 was right that the old crawler was broken (it
  requested every in-page anchor as a URL — 2,204 of 2,437 requests were refetches of pages it
  already had, answered with 429s) and wrong to remove the check; a crawler that follows
  `href`s only is site hygiene, not first-attempt correctness.
- `llms.txt`, `llms-full.txt`, an MCP server, `AGENTS.md` in the wheel, or an agent eval.
- **Doctests.** `--doctest-modules` cannot see ` ```{python} ` blocks: it collects 0 of the 55.
  Switching back to `>>>` would mean rewriting every example and losing the rendered output
  that proves it ran. Quarto executes the blocks, and the runner supplies the isolation.

## Why the plan changed

**Version 1** made a hand-written `AGENTS.md` in the wheel the main channel. It claimed agents
"that sweep a project tree or a virtualenv recognise the filename", which was never tested:
agents load `AGENTS.md` from the repository they work in, not from an installed dependency.
Every property it claimed (always installed, version-matched, offline, tested) docstrings
already have.

**Version 2** replaced it with standard mechanisms, correctly, but inherited two things it
should have questioned:

*`llms.txt`*, added in February (#903) because a respected package had a "Text formats"
section. It has no reader here: the convention names no consumer, nothing requests the file
unprompted, and MIKE IO's docs are public, crawled, and sit next to the installed package,
where `help()` is version-matched and offline. What the sites that ship it well ship is a
program — a bulk corpus, per-page markdown, an MCP endpoint (Docker), or query parameters that
record what the agent was trying to do (Pydantic). The index alone is the checkbox half. Ours
was worse than the half: the generator skipped every nested `section:` in the sidebar, so it
emitted 6 of 20 sidebar pages, 2 of 16 user-guide pages, and no descriptions at all — 0 of the
19 pages that version would have described could ever have appeared in it. It is useful where
the docs are the only record of a closed product and no model has seen them; that is the docs
theme's problem, not this repository's.

*`>>>`* was treated as a legacy to migrate away from, on the assumption that a custom runner
was needed to check `{python}` blocks — true, but 20 lines, and it bought rendered output on
every example. The alternative, doctests, is cheaper only if the examples are converted back.

The pattern in both: an artifact or a convention was adopted because it was plausible, at no
cost, and nothing had to be traded away for it. Additions get challenged as hard as removals.
