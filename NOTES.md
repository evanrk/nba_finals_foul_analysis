# Project notes — 2026 Finals interior-officiating analysis (NYK vs SAS)

## Layout
- **`finals_lib.py`** — data + reusable metrics (cache-first via nba_api; run **locally**, cloud IPs 403).
  `load_finals_raw()`, `build_master()`, `build_interior()`, `within_game_lean()`,
  `baseline_interior/team/shotmix/contact/finish_mix()`, `baseline_table()`,
  `rival_diff_in_differences()` + `plot_rival_forest()` (the §8 synthesis, shared by both inference + dialectic),
  `warm_caches()`.
- **`finals_analysis.ipynb`** — consolidated synthesis (drives → interior → baselines → PFD → shot-mix
  → contact proxies → throughline). Imports `finals_lib`. **Canonical descriptive notebook.**
- **`finals_inference.ipynb`** — the inferential case built step by step: naive test → its two flawed
  assumptions → baseline adjustment → finish-type adjustment → count model → events-vs-games. Imports
  `finals_lib` (uses `baseline_finish_mix`, `interior_finish_counts`, `classify_finish`).
- **`finals_dialectic.ipynb`** — the argument as thesis → antithesis → synthesis: the interior FTA lean
  is significant; every rival dissolves into variance (or points the wrong way); ends on the §8 forest
  plot. Uses `finals_lib.rival_diff_in_differences` + `plot_rival_forest`.
- **`analysis.ipynb`** — original drives-only (Part 1). Kept as-is.
- **`analysis_interior.ipynb`** — interior §1–7 (pre-module). Kept as-is.
- **`data/`** — all caches (raw_*.csv, finals_master.csv, baselines*.csv) + README.

To refresh data when the rate-limit is clear: `python -c "import finals_lib as fl; fl.warm_caches(force_shotmix=True, force_contact=True)"`.

## Throughline (current conclusion)
Teams equal inside by every baseline → large interior-specific Spurs FT lean in the Finals → NOT total
fouls (composition), NOT shot selection, NOT less-contested shots (Knicks were *more* contested), NOT
finish-type mix (floater-adjusted residual still ~-19 FTA for NYK; finish-adjusted rate ratio ~3x,
p≈0.007 at team-game level) → so it's **floater-RELEASE contact-avoidance OR officiating**.

Reframe from the inference notebook: vs each team's OWN baseline, the anomaly is the **Knicks
under-drawing** (~10 vs ~30 expected, -3.6σ), not the Spurs over-drawing (they're normal vs their high
baseline). Events-not-games: the naive event-level p (~2e-5) is optimistic; n=3 games = 3 clusters can't
support a game-level random effect → must pool season for trustworthy inference. Still needs blinded film
coding to separate finish-release contact from officiating.

## TODO — deferred
- [x] **Dialectic-style synthesis notebook** — done: `finals_dialectic.ipynb` (thesis/antithesis/synthesis,
  ends on the §8 forest plot).
- [ ] Pool the regular-season matchup + season for statistical power (move from descriptive to inferential).
- [ ] Gold-standard: blinded clip coding of interior possessions → uncalled-contact rate per team (inter-rater reliability).
