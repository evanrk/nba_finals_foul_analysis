# data/ — caches & recovered outputs for analysis.ipynb

## Tiered cache (how analysis.ipynb loads data)
The notebook makes **no API calls** unless it must, in this priority order:

1. **Raw-row cache** — `raw_pbp.csv`, `raw_shots.csv`, `raw_drives.csv` (full event-level rows). Preferred.
2. **Master cache** — `finals_master.csv` (aggregated table only). Used if the raw rows aren't on disk yet.
3. **Live pull** from stats.nba.com — only when no cache exists or `FORCE_LIVE=True`.
   On a live pull it **writes the raw-row cache**, so the rows are never lost again.

### To fetch & cache the raw rows (once the rate-limit resets)
In the config cell set `FORCE_LIVE = True` (or delete the cache CSVs), run once. After that the
raw-row cache exists and every run is fully offline at row-level granularity.

## Files
### Raw caches (created on the next live pull — NOT present yet)
- raw_pbp.csv     ~1,548 play-by-play event rows (fouls w/ type/official/clock, free throws, shots)
- raw_shots.csv     ~522 shot rows (zone, x/y, distance, Driving action-types, clock)
- raw_drives.csv       6 team-drive rows (DRIVES, DRIVE_FTA, DRIVE_PF, DRIVE_PASSES, ...)

### Sister-analysis caches (analysis_interior.ipynb — combined drives + paint)
- raw_paint.csv            6 team paint-touch rows for the 3 Finals games (PAINT_TOUCHES, PAINT_TOUCH_FTA, PAINT_TOUCH_FOULS)
- baselines.csv            season / playoff / matchup_h2h per-game baselines for NYK & SAS (drives + paint + combined interior rate)
- baselines_team.csv       season / playoff / matchup_h2h per-game total fouls-drawn (PFD) + FTA baselines (LeagueDashTeamStats)
- baselines_shots.csv      season / playoff / matchup_h2h interior-vs-elsewhere shot-mix + interior FG% (LeagueDashTeamShotLocations)
- baselines_contact.csv    reg-season / playoffs / FINALS tight-defended (0-4 ft) share of interior shots (LeagueDashTeamPtShot) — §8 contact proxy
- baselines_finish.csv     season + playoff interior finish-style counts (attack / floater / other) per team (ShotChartDetail) — finish-type adjustment

### Derived tables (recovered from the notebook's saved outputs — no API)
- finals_master.csv        master: drives + outcomes + finish-type counts + rates (6 rows)
- lean.csv                 within-game SAS-NYK gap in FTA/drive + floater%
- observed_vs_expected.csv expected drive-FTA + residual
- binomial_test.csv        per-game + pooled p-values
- cross_check.csv          aggregate-vs-event-level monotonicity
- foul_types.csv           series foul-subtype counts
- figure.png               the 4-panel chart
