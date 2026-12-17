
# Version v1.0 to v1.0.1
Some of these Bugs got caught during an AI-Code Review most of them are small and had no effect on the results when
used with non-synthetical measurement data. B9 was caught during a visual inspection of the "timeline" of a fully
fitted measurement day. Even the B9 fix barely changes anything on the results it was mainly in effect when truncating
the measurement data and is like the other Fixes here mostly cosmetic. B10 also came up during testing, the error message
improved here was a bit unclear.
## BUG-Fixes
- B1: NULL_DATA check of the window around the pollutant peak was computed but never applied;
  a sensor dropout could enter the pollutant template. Changes results of affected passes.
- B2: Extraction crashed with "Internal LAPACK errors" (from the savgol smoothing) when no pollutant window passed the
  NULL_DATA check.
- B3: Segment without light barrier triggers crashed with IndexError.
- B4: Noise estimation error now names min_physical_value as a possible cause. (When too much data is set to Null)
- B5: Pollutant window leaving the segment kept the status VALID (qa_counts only). Fixed with B1.
- B6: Template of zero plumes raises a clear ValueError instead of ZeroDivisionError / all-NaN.
- B7: Result table of a fitted day without passes crashed with KeyError.
- B8: Inverted peak window quantiles, e.g. (95, 5), are rejected instead of silently fitting
  with an inverted search band.
- B9: Triggers before the first data sample were all placed on sample 0 and fitted there;
  they now get their true (negative) sample index. Changes results of affected passes.
- B10: "Only N vehicle-free windows" error now states the reason and the remedies. (Improved Error Message)
-  B11: extraction_template.py crashed in print_extraction_overview on consoles without UTF-8
  (UnicodeEncodeError for "CO₂").