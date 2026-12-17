
# Version 1.0 to 1.0.1
## BUG-Fixes
- B1: NULL_DATA check of the window around the pollutant peak was computed but never applied;
  a sensor dropout could enter the pollutant template. Changes results of affected passes.
- B2: Extraction crashed with "Internal LAPACK errors" (from the savgol smoothing) when no pollutant window passed the
  NULL_DATA check.