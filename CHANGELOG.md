
# Version 1.0 to 1.0.1
## BUG-Fixes
- B1: NULL_DATA check of the window around the pollutant peak was computed but never applied;
  a sensor dropout could enter the pollutant template. Changes results of affected passes.
- B2: Extraction crashed with "Internal LAPACK errors" (from the savgol smoothing) when no pollutant window passed the
  NULL_DATA check.
- B3: Segment without light barrier triggers crashed with IndexError.
- B4: Noise estimation error now names min_physical_value as a possible cause. (When too much data is set to Null)
- B5: Pollutant window leaving the segment kept the status VALID (qa_counts only). Fixed with B1.
- B6: Template of zero plumes raises a clear ValueError instead of ZeroDivisionError / all-NaN.