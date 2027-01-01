# ADR-015: Times Are Converted to Seconds on Reading

**Status:** Accepted
**Date:** 2027-01

## Context

A dfs header stores the unit of its time axis: seconds, minutes, hours, days and so on. The times stored with the data are in the same unit. MIKE IO read them as seconds whatever the unit was. A dfs2 file with 12-hour steps in hours was read with 12-second steps, and a dfs0 file with samples over 11 years in days (`neq_daily_time_unit.dfs0`) was read as 70 minutes. Nothing warned about it.

MIKE IO always writes new files in seconds, so the other units come from other tools.

## Decision

Milliseconds, minutes, hours and days are converted to seconds in `_TimeAxis` in `dfs/_time_axis.py`, which every dfs and dfsu class goes through. The factor comes from mikecore. Times appended to an existing file are converted back to the unit of that file.

Opening a file with a time axis in months or years raises a `ValueError`, because these have no fixed length in seconds. Such files can be read with mikecore.

## Alternatives Considered

- **Refuse every unit but seconds**: No conversion to get wrong, but files whose values were read correctly would no longer open.
- **Convert months and years with a mean length**: The factor in mikecore does this, but monthly data would then drift away from the start of the month.

## Consequences

- Timestamps from files in minutes, hours and days change from wrong to correct.
- Times converted from minutes, hours and days are rounded to milliseconds, because a time such as 10:20 has no exact value in days.
- The functions in `mikeio.generic` work on the file directly and do not convert the unit yet.
