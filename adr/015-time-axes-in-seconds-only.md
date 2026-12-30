# ADR-015: Only Time Axes in Seconds Are Supported

**Status:** Accepted
**Date:** 2026-12

## Context

A dfs header stores the unit of its time axis: seconds, minutes, hours, days and so on. MIKE IO read the times stored with the data as seconds whatever the unit was. A dfs2 file with 12-hour steps in hours was read with 12-second steps, and a dfs0 file with samples over 11 years in days (`neq_daily_time_unit.dfs0`) was read as 70 minutes. Nothing warned about it.

MIKE IO always writes seconds, and of the test files only two used another unit.

## Decision

Opening or reading a file whose time axis is not in seconds raises a `ValueError` that names the unit. The check is in one place, `_TimeAxis.from_mikecore` in `dfs/_time_axis.py`, which every dfs and dfsu class goes through.

## Alternatives Considered

- **Convert to seconds on reading**: One multiplication, with a factor mikecore provides. It keeps such files readable, but every place that reads, selects, appends or copies times has to remember it, for files that are rare.
- **Let the file open and refuse only when times are needed**: Items and geometry could still be inspected, but a script would fail halfway instead of at the first line.
- **Keep reading and warn**: The timestamps would still be wrong.

## Consequences

- Files in other units, which could be read before with correct values and wrong times, no longer open. This reverses #625, which added the day-unit file as a readable example.
- Code after the check can treat every time in a file as seconds.
- The functions in `mikeio.generic` work on the file directly and do not check the unit yet.
