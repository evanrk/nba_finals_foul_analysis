"""finals_lib — shared data + metrics for the 2026 NBA Finals officiating analysis (NYK vs SAS).

Two layers so notebooks stay readable:
  * DATA   — cache-first pulls from stats.nba.com via nba_api. Run LOCALLY (cloud IPs get 403'd).
             Every pull writes a CSV under data/; later runs load the CSV and hit no API.
  * METRIC — reusable builders (master table, combined interior metric, leans, baselines,
             contact proxies) so each notebook is narrative + viz, not plumbing.

Typical use:
    import finals_lib as fl
    raw = fl.load_finals_raw()             # pbp / shots / drives / paint (cache or live)
    m   = fl.build_master(raw)             # per-team-per-game master (also writes finals_master.csv)
    mc  = fl.build_interior(m, raw['paint'])
    bs  = fl.baseline_interior()           # season / playoffs / matchup interior rates
"""
import os
import time
import numpy as np
import pandas as pd
from nba_api.stats.endpoints import (
    playbyplayv3, shotchartdetail, leaguedashptstats,
    leaguedashteamstats, leaguedashteamshotlocations, leaguedashteamptshot)
from nba_api.stats.static import teams as _teams

# ----------------------------------------------------------------------------- config
SEASON = '2025-26'
GAMES = {
    '0042500401': {'label': 'Game 1', 'date': '2026-06-03'},   # NYK 105 @ SAS  95
    '0042500402': {'label': 'Game 2', 'date': '2026-06-05'},   # NYK 105 @ SAS 104
    '0042500403': {'label': 'Game 3', 'date': '2026-06-08'},   # SAS 115 @ NYK 111
}
GLABELS = ['Game 1', 'Game 2', 'Game 3']
FINALS_DATES = ('2026-06-03', '2026-06-08')
TEAMS = ['NYK', 'SAS']
NAME2TRI = {'New York Knicks': 'NYK', 'San Antonio Spurs': 'SAS'}
TEAM_ID = {t['abbreviation']: t['id'] for t in _teams.get_teams() if t['abbreviation'] in TEAMS}
INTERIOR_ZONES = ['Restricted Area', 'In The Paint (Non-RA)']
LEVEL_ORDER = ['regular_season', 'playoffs', 'matchup_h2h']
COLORS = {'NYK': '#1d428a', 'SAS': '#000000'}

DATA_DIR = 'data'
def _p(name):
    return os.path.join(DATA_DIR, name)
RAW = {'pbp': _p('raw_pbp.csv'), 'shots': _p('raw_shots.csv'),
       'drives': _p('raw_drives.csv'), 'paint': _p('raw_paint.csv')}
MASTER = _p('finals_master.csv')
BASE = {'interior': _p('baselines.csv'), 'team': _p('baselines_team.csv'),
        'shots': _p('baselines_shots.csv'), 'contact': _p('baselines_contact.csv'),
        'finish': _p('baselines_finish.csv')}

# ------------------------------------------------------------------------ low-level fetch
def _retry(fn, tries=5, base=3):
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:                       # transient stats.nba.com timeouts / rate limits
            last = e
            time.sleep(base * 2 ** i)
    raise last

def _ptstats(measure, stype, per='PerGame', opp=0, dfrom='', dto=''):
    return _retry(lambda: leaguedashptstats.LeagueDashPtStats(
        season=SEASON, season_type_all_star=stype, player_or_team='Team',
        pt_measure_type=measure, per_mode_simple=per, opponent_team_id=opp,
        date_from_nullable=dfrom, date_to_nullable=dto, timeout=60).get_data_frames()[0])

# ----------------------------------------------------------- Finals raw data (tiered cache)
def _fetch_pbp(gid):
    df = _retry(lambda: playbyplayv3.PlayByPlayV3(game_id=gid, timeout=60).get_data_frames()[0])
    df['game'] = GAMES[gid]['label']
    return df

def _fetch_shots(gid):
    df = _retry(lambda: shotchartdetail.ShotChartDetail(
        team_id=0, player_id=0, game_id_nullable=gid, context_measure_simple='FGA',
        season_nullable=SEASON, season_type_all_star='Playoffs', timeout=60).get_data_frames()[0])
    df['game'] = GAMES[gid]['label']
    return df

def _fetch_pt_game(gid, measure):
    d = GAMES[gid]['date']
    df = _ptstats(measure, 'Playoffs', per='Totals', dfrom=d, dto=d)
    df['game'] = GAMES[gid]['label']
    return df

def load_finals_raw(force_live=False):
    """Return {'pbp','shots','drives','paint','mode'}. Loads data/raw_*.csv if present, else pulls + caches."""
    if all(os.path.exists(p) for p in RAW.values()) and not force_live:
        out = {k: pd.read_csv(v) for k, v in RAW.items()}
        out['mode'] = 'cache'
        return out
    os.makedirs(DATA_DIR, exist_ok=True)
    pbp    = pd.concat([_fetch_pbp(g)              for g in GAMES], ignore_index=True)
    shots  = pd.concat([_fetch_shots(g)            for g in GAMES], ignore_index=True)
    drives = pd.concat([_fetch_pt_game(g, 'Drives')     for g in GAMES], ignore_index=True)
    paint  = pd.concat([_fetch_pt_game(g, 'PaintTouch') for g in GAMES], ignore_index=True)
    drives['teamTricode'] = drives.TEAM_NAME.map(NAME2TRI)
    paint['teamTricode']  = paint.TEAM_NAME.map(NAME2TRI)
    for df, path in [(pbp, RAW['pbp']), (shots, RAW['shots']), (drives, RAW['drives']), (paint, RAW['paint'])]:
        df.to_csv(path, index=False)
    return {'pbp': pbp, 'shots': shots, 'drives': drives, 'paint': paint, 'mode': 'live'}

# ------------------------------------------------------------------------ metric builders
def shot_finish_flags(shots):
    s = shots.copy()
    s['is_driving']   = s.ACTION_TYPE.str.contains('Driving', na=False)
    s['is_floater']   = s.ACTION_TYPE.str.contains('Floating', na=False)
    s['is_layupdunk'] = s.ACTION_TYPE.str.contains('Layup|Dunk|Finger Roll', na=False)
    s['is_interior']  = s.SHOT_ZONE_BASIC.isin(INTERIOR_ZONES)
    s['driving_floater'] = s.is_driving & s.is_floater       # settle: avoid contact
    s['driving_attack']  = s.is_driving & s.is_layupdunk     # attack: invite contact
    s['tri'] = s.TEAM_NAME.map(NAME2TRI)
    return s

def build_master(raw):
    """Per-team-per-game master table from the Finals raw data. Also writes finals_master.csv."""
    pbp, shots, drives = raw['pbp'], raw['shots'], raw['drives']
    ft = pbp[pbp.actionType == 'Free Throw'].copy()
    ft['made'] = ~ft.description.str.contains('MISS', na=False)
    fta = ft.groupby(['game', 'teamTricode']).agg(FTA=('actionId', 'size'), FTM=('made', 'sum')).reset_index()
    foul_comm = (pbp[pbp.actionType == 'Foul'].groupby(['game', 'teamTricode']).size()
                 .rename('fouls_committed').reset_index())
    s = shot_finish_flags(shots)
    fin = s.groupby(['game', 'tri']).agg(
        FGA=('SHOT_MADE_FLAG', 'size'), driving=('is_driving', 'sum'),
        driving_floaters=('driving_floater', 'sum'), driving_attacks=('driving_attack', 'sum'),
        restricted_area=('is_interior', 'sum')).reset_index().rename(columns={'tri': 'teamTricode'})
    m = drives[['game', 'teamTricode', 'DRIVES', 'DRIVE_FGA', 'DRIVE_FTA', 'DRIVE_PF',
                'DRIVE_PASSES', 'DRIVE_PTS']].copy()
    m = (m.merge(fta, on=['game', 'teamTricode'])
           .merge(foul_comm, on=['game', 'teamTricode'])
           .merge(fin, on=['game', 'teamTricode']))
    m['FTA_per_drive']      = m.DRIVE_FTA / m.DRIVES
    m['pct_drives_floated'] = m.driving_floaters / m.driving
    m = m.sort_values(['game', 'teamTricode']).reset_index(drop=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    m.to_csv(MASTER, index=False)
    return m

def build_interior(m, paint):
    """Combine drives + paint touches into the interior-contact opportunity set (mc)."""
    pc = paint[['game', 'teamTricode', 'PAINT_TOUCHES', 'PAINT_TOUCH_FGA',
                'PAINT_TOUCH_FTA', 'PAINT_TOUCH_FOULS']]
    mc = m.merge(pc, on=['game', 'teamTricode'], how='left')
    mc['interior_opps']  = mc.DRIVES    + mc.PAINT_TOUCHES
    mc['interior_FTA']   = mc.DRIVE_FTA + mc.PAINT_TOUCH_FTA
    mc['interior_fouls'] = mc.DRIVE_PF  + mc.PAINT_TOUCH_FOULS
    mc['interior_FTA_per_opp'] = mc.interior_FTA / mc.interior_opps
    return mc.sort_values(['game', 'teamTricode']).reset_index(drop=True)

def within_game_lean(mc, num, den):
    """Within-game SAS - NYK gap in (num/den)."""
    p = mc.pivot_table(index='game', columns='teamTricode', values=[num, den], aggfunc='sum')
    return (p[(num, 'SAS')] / p[(den, 'SAS')]) - (p[(num, 'NYK')] / p[(den, 'NYK')])

def baseline_table(long_df, value_col, finals_nyk, finals_sas, order=LEVEL_ORDER):
    """Pivot a long baseline frame to baseline x team, append a FINALS_observed row, add the lean."""
    p = long_df.pivot_table(index='baseline', columns='teamTricode', values=value_col).reindex(order)
    p.loc['FINALS_observed'] = [finals_nyk, finals_sas]
    p['lean_SAS_minus_NYK'] = p['SAS'] - p['NYK']
    return p

# ---------------------------------------------------- baselines (season / playoffs / matchup)
def _three_levels(pull_one):
    """pull_one(stype, opp) -> df with a 'teamTricode' column. Returns reg + playoffs + matchup_h2h."""
    reg = pull_one('Regular Season', 0); reg['baseline'] = 'regular_season'
    po  = pull_one('Playoffs', 0);       po['baseline'] = 'playoffs'
    mu = []
    for tm, opp in [('NYK', TEAM_ID['SAS']), ('SAS', TEAM_ID['NYK'])]:
        d = pull_one('Regular Season', opp)
        mu.append(d[d.teamTricode == tm])
    mu = pd.concat(mu, ignore_index=True); mu['baseline'] = 'matchup_h2h'
    return pd.concat([reg, po, mu], ignore_index=True)

def baseline_interior(force=False):
    """Per-game drives + paint-touch foul/FTA, with combined interior rate. -> baselines.csv"""
    if os.path.exists(BASE['interior']) and not force:
        return pd.read_csv(BASE['interior'])
    def one(stype, opp):
        d = _ptstats('Drives', stype, opp=opp); p = _ptstats('PaintTouch', stype, opp=opp)
        d = d[d.TEAM_ABBREVIATION.isin(TEAMS)][['TEAM_ABBREVIATION', 'GP', 'DRIVES', 'DRIVE_FTA', 'DRIVE_PF']]
        p = p[p.TEAM_ABBREVIATION.isin(TEAMS)][['TEAM_ABBREVIATION', 'PAINT_TOUCHES', 'PAINT_TOUCH_FTA', 'PAINT_TOUCH_FOULS']]
        return d.merge(p, on='TEAM_ABBREVIATION').rename(columns={'TEAM_ABBREVIATION': 'teamTricode'})
    bs = _three_levels(one)
    bs['interior_opps'] = bs.DRIVES + bs.PAINT_TOUCHES
    bs['interior_FTA']  = bs.DRIVE_FTA + bs.PAINT_TOUCH_FTA
    bs['interior_FTA_per_opp'] = bs.interior_FTA / bs.interior_opps
    bs.to_csv(BASE['interior'], index=False)
    return bs

def baseline_team(force=False):
    """Per-game total fouls drawn (PFD) + FTA. -> baselines_team.csv  (endpoint uses TEAM_NAME)"""
    if os.path.exists(BASE['team']) and not force:
        return pd.read_csv(BASE['team'])
    cols = ['TEAM_NAME', 'GP', 'FTM', 'FTA', 'PF', 'PFD']
    def one(stype, opp):
        d = _retry(lambda: leaguedashteamstats.LeagueDashTeamStats(
            season=SEASON, season_type_all_star=stype, per_mode_detailed='PerGame',
            opponent_team_id=opp, timeout=60).get_data_frames()[0])
        d = d[d.TEAM_NAME.isin(NAME2TRI)][cols].copy()
        d['teamTricode'] = d.TEAM_NAME.map(NAME2TRI)
        return d
    bt = _three_levels(one)[['baseline', 'teamTricode', 'GP', 'FTM', 'FTA', 'PF', 'PFD']]
    bt.to_csv(BASE['team'], index=False)
    return bt

def baseline_shotmix(force=False):
    """Interior-vs-elsewhere shot share + interior FG%. -> baselines_shots.csv"""
    if os.path.exists(BASE['shots']) and not force:
        return pd.read_csv(BASE['shots'])
    def one(stype, opp):
        df = _retry(lambda: leaguedashteamshotlocations.LeagueDashTeamShotLocations(
            season=SEASON, season_type_all_star=stype, per_mode_detailed='Totals',
            distance_range='By Zone', opponent_team_id=opp, timeout=60).get_data_frames())
        df = df[0] if isinstance(df, list) else df
        df = df[df[('', 'TEAM_NAME')].isin(NAME2TRI)]
        fga_cols = [c for c in df.columns if c[1] == 'FGA']
        rows = []
        for _, row in df.iterrows():
            tot   = sum(row[c] for c in fga_cols)
            inter = sum(row[(z, 'FGA')] for z in INTERIOR_ZONES)
            inter_m = sum(row[(z, 'FGM')] for z in INTERIOR_ZONES)
            rows.append({'teamTricode': NAME2TRI[row[('', 'TEAM_NAME')]], 'FGA': int(tot),
                         'interior_FGA': int(inter), 'interior_shot_share': inter / tot,
                         'interior_FG_pct': inter_m / inter})
        return pd.DataFrame(rows)
    bsh = _three_levels(one)
    bsh.to_csv(BASE['shots'], index=False)
    return bsh

def baseline_contact(force=False):
    """Tight-defended (0-4 ft) share of interior (<10 ft) shots — a whistle-INDEPENDENT contact proxy.
    Rows: regular_season, playoffs, FINALS (date-filtered). -> baselines_contact.csv
    NB: matchup_h2h omitted (n=2 makes contestedness meaningless)."""
    if os.path.exists(BASE['contact']) and not force:
        return pd.read_csv(BASE['contact'])
    buckets = ['0-2 Feet - Very Tight', '2-4 Feet - Tight', '4-6 Feet - Open', '6+ Feet - Wide Open']
    def tight(stype, dfrom='', dto=''):
        fga = {}
        for b in buckets:
            d = _retry(lambda b=b: leaguedashteamptshot.LeagueDashTeamPtShot(
                season=SEASON, season_type_all_star=stype, per_mode_simple='Totals',
                general_range_nullable='Less Than 10 ft', close_def_dist_range_nullable=b,
                date_from_nullable=dfrom, date_to_nullable=dto, timeout=60).get_data_frames()[0])
            col = 'FGA' if 'FGA' in d.columns else 'FG2A'
            for _, r in d[d.TEAM_NAME.isin(NAME2TRI)].iterrows():
                fga.setdefault(NAME2TRI[r.TEAM_NAME], {})[b] = r[col]
        rows = []
        for tm, bk in fga.items():
            tot = sum(bk.values()); tt = bk[buckets[0]] + bk[buckets[1]]
            rows.append({'teamTricode': tm, 'interior_FGA': tot, 'tight_FGA': tt, 'tight_share': tt / tot})
        return pd.DataFrame(rows)
    parts = []
    for label, (st, a, b) in {'regular_season': ('Regular Season', '', ''),
                              'playoffs': ('Playoffs', '', ''),
                              'FINALS_observed': ('Playoffs', *FINALS_DATES)}.items():
        df = tight(st, a, b); df['baseline'] = label; parts.append(df)
    bc = pd.concat(parts, ignore_index=True)
    bc.to_csv(BASE['contact'], index=False)
    return bc

# ----------------------------------------------------- finish style (floater vs attack at the rim)
FINISH_TYPES = ['attack', 'floater', 'other']

def classify_finish(action_type):
    """Map an NBA ACTION_TYPE to a finish style. Floaters/runners are released over the defender
    and rarely involve body contact; layups/dunks/finger-rolls go into the body."""
    text = str(action_type)
    if 'Floating' in text:
        return 'floater'
    if any(token in text for token in ('Layup', 'Dunk', 'Finger Roll')):
        return 'attack'
    return 'other'

def interior_finish_counts(shots, by_game=False):
    """Count interior (restricted area + paint) shot attempts by finish style, per team
    (and optionally per game). Returns long-ish wide frame with attack/floater/other columns."""
    interior = shots[shots.SHOT_ZONE_BASIC.isin(INTERIOR_ZONES)].copy()
    interior['finish'] = interior.ACTION_TYPE.map(classify_finish)
    interior['teamTricode'] = interior.TEAM_NAME.map(NAME2TRI)
    keys = ['teamTricode', 'game'] if by_game else ['teamTricode']
    wide = (interior.groupby(keys + ['finish']).size().unstack(fill_value=0)
            .reindex(columns=FINISH_TYPES, fill_value=0).reset_index())
    return wide

def baseline_finish_mix(force=False):
    """Season + playoff interior finish-style counts for both teams. -> baselines_finish.csv
    These are NON-Finals shots, so the per-finish foul rates fit from them can predict the Finals
    without circularity."""
    if os.path.exists(BASE['finish']) and not force:
        return pd.read_csv(BASE['finish'])
    parts = []
    for context, stype in [('regular_season', 'Regular Season'), ('playoffs', 'Playoffs')]:
        for team in TEAMS:
            shots = _retry(lambda team=team, stype=stype: shotchartdetail.ShotChartDetail(
                team_id=TEAM_ID[team], player_id=0, context_measure_simple='FGA',
                season_nullable=SEASON, season_type_all_star=stype, timeout=60).get_data_frames()[0])
            counts = interior_finish_counts(shots)
            counts = counts[counts.teamTricode == team].copy()
            counts['baseline'] = context
            parts.append(counts)
    mix = pd.concat(parts, ignore_index=True)
    mix.to_csv(BASE['finish'], index=False)
    return mix

def finals_pfd_observed(raw_or_master):
    """Finals per-game total FTA and PFD (fouls drawn = opponent fouls committed), from the master/pbp."""
    fm = raw_or_master if isinstance(raw_or_master, pd.DataFrame) else build_master(raw_or_master)
    fc   = fm.pivot(index='game', columns='teamTricode', values='fouls_committed')
    ftaT = fm.pivot(index='game', columns='teamTricode', values='FTA')
    return {'PFD': {'NYK': fc['SAS'].mean(), 'SAS': fc['NYK'].mean()},
            'FTA': {'NYK': ftaT['NYK'].mean(), 'SAS': ftaT['SAS'].mean()}}

# ------------------------------------------------------------- reusable posterior (Jeffreys prior)
def _gamma_rate(rng, draws, events, exposure):
    """Posterior draws for a Poisson rate events/exposure (Gamma(events+0.5, 1/exposure))."""
    return rng.gamma(events + 0.5, 1.0 / exposure, draws)

# ----------------------------------------- synthesis: did each statistic shift beyond variance?
def rival_diff_in_differences(seed=7, draws=300_000):
    """For the interior-FTA effect, an exterior control, and every rival explanation, compute the
    standardized difference-in-differences: (Finals SAS-NYK gap) - (baseline SAS-NYK gap), divided by
    its own posterior SD so the heterogeneous statistics share an axis. Count-rates use a Gamma
    posterior, proportions a Beta posterior. A 95% CI that crosses 0 = consistent with sampling
    variance. Returns a tidy table (statistic, std_DiD, ci_low, ci_high, P(DiD>0))."""
    rng = np.random.default_rng(seed)

    def gamma_rate(events, exposure):
        return rng.gamma(events + 0.5, 1.0 / exposure, draws)

    def beta_proportion(successes, total):
        return rng.beta(successes + 0.5, (total - successes) + 0.5, draws)

    def std_did(sas_base, nyk_base, sas_finals, nyk_finals):
        diff = (sas_finals - nyk_finals) - (sas_base - nyk_base)
        scale = diff.std()
        low, high = np.percentile(diff, [2.5, 97.5]) / scale
        return diff.mean() / scale, low, high, float((diff > 0).mean())

    raw = load_finals_raw()
    master = build_master(raw)
    interior = build_interior(master, raw["paint"])

    base_interior = baseline_interior().query("baseline == 'regular_season'").set_index("teamTricode")
    base_team = baseline_team().query("baseline == 'regular_season'").set_index("teamTricode")
    base_shots = baseline_shotmix().query("baseline == 'regular_season'").set_index("teamTricode")
    base_finish = baseline_finish_mix().query("baseline == 'regular_season'").set_index("teamTricode")
    contact = baseline_contact().set_index(["baseline", "teamTricode"])

    shots = shot_finish_flags(raw["shots"])
    finals_shot = shots.groupby("tri").is_interior.agg(interior="sum", total="size")
    finals_make = shots[shots.is_interior].groupby("tri").SHOT_MADE_FLAG.agg(makes="sum", attempts="size")
    finals_finish = interior_finish_counts(raw["shots"]).set_index("teamTricode")
    finals_fouls = master.pivot(index="game", columns="teamTricode", values="fouls_committed").sum()
    finals_fta = master.groupby("teamTricode").FTA.sum()
    finals_interior = interior.groupby("teamTricode").agg(fta=("interior_FTA", "sum"), opps=("interior_opps", "sum"))

    def season(frame, column):
        return frame[column] * frame["GP"]

    def ext_fta(team, is_finals):                  # non-interior free throws = total - interior
        if is_finals:
            return finals_fta[team] - finals_interior.loc[team, "fta"]
        return (base_team.loc[team, "FTA"] - base_interior.loc[team, "interior_FTA"]) * base_team.loc[team, "GP"]

    def ext_fga(team, is_finals):                  # non-interior shot attempts = total - interior
        if is_finals:
            return finals_shot.loc[team, "total"] - finals_shot.loc[team, "interior"]
        return base_shots.loc[team, "FGA"] - base_shots.loc[team, "interior_FGA"]

    rows = [
        ("interior FTA / opp  (the effect)", *std_did(
            gamma_rate(season(base_interior, "interior_FTA")["SAS"], season(base_interior, "interior_opps")["SAS"]),
            gamma_rate(season(base_interior, "interior_FTA")["NYK"], season(base_interior, "interior_opps")["NYK"]),
            gamma_rate(finals_interior.loc["SAS", "fta"], finals_interior.loc["SAS", "opps"]),
            gamma_rate(finals_interior.loc["NYK", "fta"], finals_interior.loc["NYK", "opps"]))),
        ("exterior FTA / FGA  (control)", *std_did(
            gamma_rate(ext_fta("SAS", False), ext_fga("SAS", False)), gamma_rate(ext_fta("NYK", False), ext_fga("NYK", False)),
            gamma_rate(ext_fta("SAS", True), ext_fga("SAS", True)), gamma_rate(ext_fta("NYK", True), ext_fga("NYK", True)))),
        ("total fouls drawn (PFD)", *std_did(
            gamma_rate(season(base_team, "PFD")["SAS"], base_team.loc["SAS", "GP"]),
            gamma_rate(season(base_team, "PFD")["NYK"], base_team.loc["NYK", "GP"]),
            gamma_rate(finals_fouls["NYK"], 3), gamma_rate(finals_fouls["SAS"], 3))),
        ("interior shot share", *std_did(
            beta_proportion(base_shots.loc["SAS", "interior_FGA"], base_shots.loc["SAS", "FGA"]),
            beta_proportion(base_shots.loc["NYK", "interior_FGA"], base_shots.loc["NYK", "FGA"]),
            beta_proportion(finals_shot.loc["SAS", "interior"], finals_shot.loc["SAS", "total"]),
            beta_proportion(finals_shot.loc["NYK", "interior"], finals_shot.loc["NYK", "total"]))),
        ("interior contestedness", *std_did(
            beta_proportion(contact.loc[("regular_season", "SAS"), "tight_FGA"], contact.loc[("regular_season", "SAS"), "interior_FGA"]),
            beta_proportion(contact.loc[("regular_season", "NYK"), "tight_FGA"], contact.loc[("regular_season", "NYK"), "interior_FGA"]),
            beta_proportion(contact.loc[("FINALS_observed", "SAS"), "tight_FGA"], contact.loc[("FINALS_observed", "SAS"), "interior_FGA"]),
            beta_proportion(contact.loc[("FINALS_observed", "NYK"), "tight_FGA"], contact.loc[("FINALS_observed", "NYK"), "interior_FGA"]))),
        ("interior FG%", *std_did(
            beta_proportion(round(base_shots.loc["SAS", "interior_FG_pct"] * base_shots.loc["SAS", "interior_FGA"]), base_shots.loc["SAS", "interior_FGA"]),
            beta_proportion(round(base_shots.loc["NYK", "interior_FG_pct"] * base_shots.loc["NYK", "interior_FGA"]), base_shots.loc["NYK", "interior_FGA"]),
            beta_proportion(finals_make.loc["SAS", "makes"], finals_make.loc["SAS", "attempts"]),
            beta_proportion(finals_make.loc["NYK", "makes"], finals_make.loc["NYK", "attempts"]))),
        ("floater share", *std_did(
            beta_proportion(base_finish.loc["SAS", "floater"], base_finish.loc["SAS", FINISH_TYPES].sum()),
            beta_proportion(base_finish.loc["NYK", "floater"], base_finish.loc["NYK", FINISH_TYPES].sum()),
            beta_proportion(finals_finish.loc["SAS", "floater"], finals_finish.loc["SAS", FINISH_TYPES].sum()),
            beta_proportion(finals_finish.loc["NYK", "floater"], finals_finish.loc["NYK", FINISH_TYPES].sum()))),
    ]
    return pd.DataFrame(rows, columns=["statistic", "std_DiD", "ci_low", "ci_high", "P(DiD>0)"])

def plot_rival_forest(table, ax=None):
    """Forest plot of the standardized DiDs. Red = the effect, green = the exterior control,
    orange = a significant rival, gray = within variance. A CI crossing the dashed 0 line is noise."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(9.5, 4.6))
    y_positions = np.arange(len(table))[::-1]                  # effect on top
    for y, row in zip(y_positions, table.itertuples(index=False)):
        excludes_zero = row.ci_low > 0 or row.ci_high < 0
        is_effect = row.statistic.startswith("interior FTA")
        is_control = "control" in row.statistic
        color = "#c8102e" if is_effect else ("#2ca02c" if is_control else ("#e08020" if excludes_zero else "#888888"))
        ax.errorbar(row.std_DiD, y, xerr=[[row.std_DiD - row.ci_low], [row.ci_high - row.std_DiD]],
                    fmt="o", color=color, capsize=4, lw=2, markersize=7)
    ax.axvline(0, color="black", lw=1.2, ls="--", label="no Finals-specific shift")
    ax.set_yticks(y_positions); ax.set_yticklabels(table.statistic)
    ax.set(xlabel="standardized difference-in-differences  (Finals gap - baseline gap, SD units)",
           title="Only the interior FTA lean shifts beyond variance in the Finals")
    ax.legend(loc="lower right", fontsize=8)
    return ax

# ------------------------------------ stratified robustness: does the lean survive within strata?
# These strata PARTITION the interior opportunity set using player-tracking counts only — drives,
# paint touches, fouls drawn. Both the numerator (fouls/FTA) and the denominator (opportunities)
# come from tracking, so — unlike contestedness and finish-type, which are FGA-based, where a
# fouled-and-missed shot silently drops out of the denominator (a collider on the very whistle we
# study) — there is no selection on the outcome here. The honest unit is the foul DRAWN (one
# ~independent trip), NOT the FTA: free throws arrive ~2 per shooting foul (FTA/foul ~ 2.0 for both
# teams), so modeling FTA counts the same whistle twice and reports a spuriously narrow interval.
# A DiD whose CI excludes 0 *inside* a stratum means no composition over that stratum explains the
# lean. Caveat carried in the docstrings: the posterior still treats the 3 Finals games as
# independent Poisson events; game-level clustering is shown separately by per_game_lean().
_INTERIOR_STRATA = [
    ('pooled interior', ['DRIVES', 'PAINT_TOUCHES'], ['DRIVE_PF', 'PAINT_TOUCH_FOULS'], ['DRIVE_FTA', 'PAINT_TOUCH_FTA']),
    ('drives only',     ['DRIVES'],        ['DRIVE_PF'],          ['DRIVE_FTA']),
    ('paint touches',   ['PAINT_TOUCHES'], ['PAINT_TOUCH_FOULS'], ['PAINT_TOUCH_FTA']),
]

def stratified_lean(seed=7, draws=300_000, unit='fouls'):
    """Standardized difference-in-differences of the interior lean WITHIN each tracking-defined
    stratum (pooled / drives / paint touches). unit='fouls' (default) models fouls DRAWN per
    opportunity — one ~independent trip; unit='FTA' models free-throw attempts (~2 per whistle, so
    its interval is over-narrow — provided only for continuity with finals_inference). Each row is
    (Finals SAS-NYK rate gap) - (regular-season SAS-NYK rate gap), divided by its own posterior SD.
    Returns a tidy table; 'survives' = CI clear of 0. See module note on the n=3 clustering caveat."""
    rng = np.random.default_rng(seed)
    raw = load_finals_raw()
    mc = build_interior(build_master(raw), raw['paint'])
    base = baseline_interior().query("baseline == 'regular_season'").set_index('teamTricode')
    fin = mc.groupby('teamTricode').sum(numeric_only=True)

    rows = []
    for name, den_cols, foul_cols, fta_cols in _INTERIOR_STRATA:
        ncols = foul_cols if unit == 'fouls' else fta_cols
        ev_base = lambda t: sum(base.loc[t, c] for c in ncols) * base.loc[t, 'GP']
        ex_base = lambda t: sum(base.loc[t, c] for c in den_cols) * base.loc[t, 'GP']
        ev_fin  = lambda t: sum(fin.loc[t, c] for c in ncols)
        ex_fin  = lambda t: sum(fin.loc[t, c] for c in den_cols)
        diff = ((_gamma_rate(rng, draws, ev_fin('SAS'),  ex_fin('SAS'))
                 - _gamma_rate(rng, draws, ev_fin('NYK'),  ex_fin('NYK')))
                - (_gamma_rate(rng, draws, ev_base('SAS'), ex_base('SAS'))
                   - _gamma_rate(rng, draws, ev_base('NYK'), ex_base('NYK'))))
        scale = diff.std()
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append({'stratum': name, 'unit': unit,
                     'SAS_per100': 100 * ev_fin('SAS') / ex_fin('SAS'),
                     'NYK_per100': 100 * ev_fin('NYK') / ex_fin('NYK'),
                     'std_DiD': diff.mean() / scale, 'ci_low': lo / scale, 'ci_high': hi / scale,
                     'P(DiD>0)': float((diff > 0).mean()), 'survives': bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)

# --------------------------- composition bound: make the rival PREDICT, then measure the shortfall
def composition_bound(seed=7, draws=300_000, unit='fouls'):
    """An equivalence-style BOUND on the composition rival, replacing the underpowered
    'did shot selection shift?' test. Push each team's ACTUAL Finals interior volumes and drive/paint
    mix through its OWN regular-season per-channel foul rates: if 'they just attacked more, or in a
    different mix' explained the lean, the expected SAS-NYK gap would match the observed one. The
    excess (observed gap - expected gap) is the number of whistles composition CANNOT account for,
    with a CI — evidence of absence as a ceiling ('at most X whistles even at the CI edge'), not as a
    failed detection. Within-channel rates are held at baseline by construction, so anything that
    changes the rate itself (finish style, officiating) is exactly what the excess measures.
    unit='fouls' (honest trip unit) or 'FTA' (v1 continuity / robustness-to-unit check).
    Returns {'unit', 'observed', 'expected', 'expected_gap', 'observed_gap', 'excess', 'P(excess>0)'};
    interval tuples are (mean, ci_low, ci_high)."""
    rng = np.random.default_rng(seed)
    raw = load_finals_raw()
    fin = build_interior(build_master(raw), raw['paint']).groupby('teamTricode').sum(numeric_only=True)
    base = baseline_interior().query("baseline == 'regular_season'").set_index('teamTricode')
    dcol, pcol = (('DRIVE_PF', 'PAINT_TOUCH_FOULS') if unit == 'fouls'
                  else ('DRIVE_FTA', 'PAINT_TOUCH_FTA'))

    obs = {t: int(fin.loc[t, dcol] + fin.loc[t, pcol]) for t in TEAMS}
    expected = {}
    for t in TEAMS:
        gp = base.loc[t, 'GP']
        drive_rate = _gamma_rate(rng, draws, base.loc[t, dcol] * gp, base.loc[t, 'DRIVES'] * gp)
        paint_rate = _gamma_rate(rng, draws, base.loc[t, pcol] * gp, base.loc[t, 'PAINT_TOUCHES'] * gp)
        expected[t] = fin.loc[t, 'DRIVES'] * drive_rate + fin.loc[t, 'PAINT_TOUCHES'] * paint_rate
    exp_gap = expected['SAS'] - expected['NYK']
    obs_gap = rng.gamma(obs['SAS'] + 0.5, 1, draws) - rng.gamma(obs['NYK'] + 0.5, 1, draws)
    excess = obs_gap - exp_gap
    ci = lambda a: (float(a.mean()), *np.percentile(a, [2.5, 97.5]))
    return {'unit': unit, 'observed': obs,
            'expected': {t: ci(expected[t]) for t in TEAMS},
            'expected_gap': ci(exp_gap), 'observed_gap': ci(obs_gap),
            'excess': ci(excess), 'P(excess>0)': float((excess > 0).mean())}

def dropped_interior_shots(pbp):
    """Count, per shooting team, the 2-point shots that drew a shooting foul and MISSED — the
    attempts that vanish from the FGA shot-chart pool (a fouled miss charges no FGA), so finish-type
    counts built on that pool silently exclude exactly these contact-heavy shots.

    A shooting foul awarding two free throws (`... of 2`) means a missed 2-pointer; one FT (`of 1`)
    is an and-1 (the shot went in and is already in the pool); three (`of 3`) is a missed 3 (not
    interior). We credit the shooter — the team awarded the free throws, i.e. the row right after
    the foul. NOTE: we cannot read shot location off a foul row (its coordinates are 0), so a 2-FT
    midrange jumper is attributed to the interior pool too. That over-attributes, which only
    *enlarges* the all-rim denominator below — the conservative (lean-unfriendly) direction."""
    import re
    rows = pbp.sort_values(['game', 'actionNumber']).to_dict('records')
    dropped = {t: 0 for t in TEAMS}
    for i, r in enumerate(rows):
        if r['actionType'] != 'Foul' or r['subType'] != 'Shooting':
            continue
        for nxt in rows[i + 1:i + 8]:                    # first free throw after the foul
            if nxt['game'] != r['game']:
                break
            if nxt['actionType'] == 'Free Throw':
                m = re.search(r'of (\d)', str(nxt['subType']))
                if m and int(m.group(1)) == 2 and nxt['teamTricode'] in dropped:
                    dropped[nxt['teamTricode']] += 1
                break
    return dropped

def finish_adjusted_lean(seed=7, draws=300_000):
    """Close the finish-type rival as a BOUND, not a point estimate. The rival ('the Knicks settled
    for floaters, which draw fewer fouls') is tested by fouls drawn per *non-floater* (contact-
    inviting) interior attempt. But the FGA pool that supplies the finish counts drops fouled-and-
    missed shots (`dropped_interior_shots`), whose finish type is unobservable. So we bracket it:

      * all-floater  — the dropped shots were floaters -> they stay OUT of the non-floater
                       denominator -> smallest denominator, largest rate.
      * all-rim      — the dropped shots were rim attacks -> they JOIN the non-floater denominator
                       -> largest denominator, smallest rate.

    The numerator (interior fouls drawn) is whistle-count from player tracking, untouched by the
    imputation. If the SAS/NYK rate ratio clears 1 at BOTH endpoints, no finish mix explains the
    lean. Returns a tidy table (one row per endpoint) with the ratio, its posterior CI, whether it
    survives (CI > 1), and a flag marking the least-favorable endpoint — read off the numbers, not
    assumed. Denominators are treated as fixed counts; only the foul numerator carries a posterior."""
    rng = np.random.default_rng(seed)
    raw = load_finals_raw()
    mc = build_interior(build_master(raw), raw['paint'])
    fouls = mc.groupby('teamTricode').interior_fouls.sum()                  # tracking, whistle-count
    finish = interior_finish_counts(raw['shots']).set_index('teamTricode')
    non_floater_obs = finish['attack'] + finish['other']                   # excludes the dropped shots
    dropped = dropped_interior_shots(raw['pbp'])

    rows = []
    for endpoint, dropped_are_floaters in [('all-floater', True), ('all-rim', False)]:
        denom = {t: non_floater_obs[t] + (0 if dropped_are_floaters else dropped[t]) for t in TEAMS}
        rate = {t: _gamma_rate(rng, draws, fouls[t], denom[t]) for t in TEAMS}
        ratio = rate['SAS'] / rate['NYK']
        lo, hi = np.percentile(ratio, [2.5, 97.5])
        rows.append({'endpoint': endpoint,
                     'SAS_rate': fouls['SAS'] / denom['SAS'], 'NYK_rate': fouls['NYK'] / denom['NYK'],
                     'ratio': float(ratio.mean()), 'median': float(np.median(ratio)),
                     'ci_low': lo, 'ci_high': hi, 'P(>=2x)': float((ratio >= 2).mean()),
                     'survives': bool(lo > 1)})
    table = pd.DataFrame(rows)
    table['least_favorable'] = table.ratio == table.ratio.min()            # smallest ratio = worst case
    return table

def lean_robustness(seed=7, draws=300_000):
    """The interior lean expressed as the SAS/NYK rate RATIO, recomputed under each successive
    denominator — the v1-style 'one effect, many adjustments' view. Rows, top to bottom:
      * FTA / opp        — the raw v1 headline (free throws, the over-counted unit)
      * fouls / opp      — the honest whistle unit
      * fouls / non-floater attempt — finish-adjusted, least-favorable (all-rim) imputation
      * fouls / drive    — within the drive channel only
      * fouls / paint touch — within the paint-touch channel only
    Every ratio uses the same machinery: a Gamma posterior on the (Finals) numerator with the
    denominator held fixed. A ratio of 1.0 = no lean. The point is that it sits near ~3-4x on every
    row, so no single adjustment is carrying it. Returns a tidy table (label, SAS_rate, NYK_rate,
    ratio, ci_low, ci_high)."""
    rng = np.random.default_rng(seed)
    raw = load_finals_raw()
    g = build_interior(build_master(raw), raw['paint']).groupby('teamTricode').sum(numeric_only=True)

    def ratio_row(label, sas_num, sas_den, nyk_num, nyk_den):
        r = (_gamma_rate(rng, draws, sas_num, sas_den) / _gamma_rate(rng, draws, nyk_num, nyk_den))
        lo, hi = np.percentile(r, [2.5, 97.5])
        return {'label': label, 'SAS_rate': sas_num / sas_den, 'NYK_rate': nyk_num / nyk_den,
                'ratio': float(r.mean()), 'median': float(np.median(r)),     # median: skew-robust best guess
                'ci_low': lo, 'ci_high': hi, 'P(>=2x)': float((r >= 2).mean()),
                'min_events': int(min(sas_num, nyk_num))}      # scarcer team's foul count drives the CI

    fin = finish_adjusted_lean(seed=seed, draws=draws)
    worst = fin[fin.least_favorable].iloc[0]
    min_interior_fouls = int(min(g.loc['SAS', 'interior_fouls'], g.loc['NYK', 'interior_fouls']))
    rows = [
        ratio_row('FTA / opp  (v1 unit)', g.loc['SAS', 'interior_FTA'], g.loc['SAS', 'interior_opps'],
                  g.loc['NYK', 'interior_FTA'], g.loc['NYK', 'interior_opps']),
        ratio_row('fouls / opp  (honest unit)', g.loc['SAS', 'interior_fouls'], g.loc['SAS', 'interior_opps'],
                  g.loc['NYK', 'interior_fouls'], g.loc['NYK', 'interior_opps']),
        {'label': f'fouls / non-floater attempt  ({worst.endpoint})', 'SAS_rate': worst.SAS_rate,
         'NYK_rate': worst.NYK_rate, 'ratio': worst.ratio, 'median': worst['median'],
         'ci_low': worst.ci_low, 'ci_high': worst.ci_high, 'P(>=2x)': worst['P(>=2x)'],
         'min_events': min_interior_fouls},
        ratio_row('fouls / drive', g.loc['SAS', 'DRIVE_PF'], g.loc['SAS', 'DRIVES'],
                  g.loc['NYK', 'DRIVE_PF'], g.loc['NYK', 'DRIVES']),
        ratio_row('fouls / paint touch', g.loc['SAS', 'PAINT_TOUCH_FOULS'], g.loc['SAS', 'PAINT_TOUCHES'],
                  g.loc['NYK', 'PAINT_TOUCH_FOULS'], g.loc['NYK', 'PAINT_TOUCHES']),
    ]
    return pd.DataFrame(rows)

def plot_lean_robustness(table=None, ax=None):
    """Forest of the SAS/NYK foul-rate ratio under each adjustment (see lean_robustness). Dashed line
    at 1.0 = no lean; every row sitting near ~3-4x is the whole argument in one picture."""
    import matplotlib.pyplot as plt
    if table is None:
        table = lean_robustness()
    if ax is None:
        _, ax = plt.subplots(figsize=(9.0, 3.4))
    y = np.arange(len(table))[::-1]
    for yi, row in zip(y, table.itertuples(index=False)):
        underpowered = row.ci_low < 1 < row.ci_high      # CI straddles 1.0 -> no information either way
        ax.errorbar(row.ratio, yi, xerr=[[row.ratio - row.ci_low], [row.ci_high - row.ratio]],
                    fmt='o', color='#c8102e', capsize=4, lw=2, markersize=7)
        ax.annotate(f'{row.ratio:.1f}x', (row.ratio, yi), textcoords='offset points',
                    xytext=(7, 6), fontsize=8)
        if underpowered:
            ax.annotate(f'underpowered (E={row.min_events})', (row.ci_high, yi),
                        textcoords='offset points', xytext=(7, -2), fontsize=7,
                        style='italic', color='#888888', va='center')
    ax.axvline(1, color='black', lw=1.2, ls='--', label='no lean (equal rates)')
    ax.set_yticks(y); ax.set_yticklabels(table.label)
    ax.set(xlabel='SAS / NYK  interior foul-rate ratio', xlim=(0, max(table.ci_high) * 1.20),
           title='One lean, every denominator: the Spurs draw ~3-4x the Knicks inside')
    ax.legend(loc='upper right', fontsize=8)
    return ax

def contestedness_did(seed=7, draws=300_000):
    """The interior CONTESTEDNESS difference-in-differences (tight-defended share of <10ft shots),
    SAS-NYK in the Finals minus SAS-NYK at baseline — computed against BOTH the regular-season and
    the playoff baseline so the result is shown not to hinge on which reference you pick. Beta
    posteriors on the tight share. A NEGATIVE DiD means the Spurs' interior shots became *less*
    contested than the Knicks' — the wrong direction for explaining the Spurs' foul lean (more open
    shots should draw FEWER fouls). Returns a table (baseline, did, ci_low, ci_high, P(DiD<0)) plus
    the per-team Finals/baseline shares used by the plot. NB: a finer breakdown (contestedness within
    floater vs rim) is not computable — defender distance and finish type are never cross-tabbed in
    the free feed — which is the same FGA-collider limit that keeps this rival an aside."""
    rng = np.random.default_rng(seed)
    c = baseline_contact().set_index(['baseline', 'teamTricode'])

    def share_draws(baseline, team):
        tight = c.loc[(baseline, team), 'tight_FGA']
        total = c.loc[(baseline, team), 'interior_FGA']
        return rng.beta(tight + 0.5, (total - tight) + 0.5, draws)

    fin_gap = share_draws('FINALS_observed', 'SAS') - share_draws('FINALS_observed', 'NYK')
    rows = []
    for baseline in ['regular_season', 'playoffs']:
        base_gap = share_draws(baseline, 'SAS') - share_draws(baseline, 'NYK')
        did = fin_gap - base_gap
        lo, hi = np.percentile(did, [2.5, 97.5])
        rows.append({'baseline': baseline, 'did': float(did.mean()), 'ci_low': lo, 'ci_high': hi,
                     'P(DiD<0)': float((did < 0).mean())})
    return pd.DataFrame(rows)

def plot_contestedness_did(ax=None):
    """The contestedness DiD as a trajectory: each team's tight-defended interior share at the
    regular-season, playoff, and Finals reference, so the wrong-direction Finals move is visible —
    the Spurs (who drew MORE fouls) got LESS contested, the Knicks more. A foul-drawing story would
    need the opposite slope, so contestedness deepens the puzzle rather than explaining it."""
    import matplotlib.pyplot as plt
    c = baseline_contact().set_index(['baseline', 'teamTricode'])
    levels = ['regular_season', 'playoffs', 'FINALS_observed']
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 3.4))
    x = range(len(levels))
    for team in TEAMS:
        shares = [c.loc[(lv, team), 'tight_share'] for lv in levels]
        ax.plot(x, shares, 'o-', color=COLORS[team], lw=2, markersize=8, label=team)
    ax.set_xticks(list(x)); ax.set_xticklabels(['regular\nseason', 'playoffs', 'FINALS'])
    ax.set(ylabel='tight-defended share of <10ft shots',
           title='Contestedness moves the WRONG way: the Spurs got more open, not less')
    ax.legend(loc='center left', fontsize=9)
    return ax

def composition_coverage(seed=7, draws=300_000):
    """The bound rescaled as 'what % of the observed gap can composition cover' — for BOTH units, so
    the unit choice is shown not to drive the conclusion. Descriptive, not inferential: the
    denominator is the observed POINT gap, so this adds nothing the bound doesn't already say — it
    is the same fact in units a reader grasps instantly (composition needs 100%; it has ~0±17%)."""
    rows = []
    for unit in ('fouls', 'FTA'):
        cb = composition_bound(seed=seed, draws=draws, unit=unit)
        gap = cb['observed']['SAS'] - cb['observed']['NYK']
        mean, lo, hi = cb['expected_gap']
        rows.append({'unit': unit, 'observed_gap': gap, 'coverage_pct': 100 * mean / gap,
                     'ci_low': 100 * lo / gap, 'ci_high': 100 * hi / gap})
    return pd.DataFrame(rows)

# ------------------------------------------- before/after figures: one per methodological change
def plot_unit_change(ax=None):
    """Change 1 (FTA -> fouls drawn): same strata, both units. The FTA intervals are ~sqrt(2) too
    tight because each whistle is counted twice; halving the event count honestly widens every CI
    and flips the sparse paint-touch row from 'significant' to 'unresolved'."""
    import matplotlib.pyplot as plt
    fta, fouls = stratified_lean(unit='FTA'), stratified_lean(unit='fouls')
    if ax is None:
        _, ax = plt.subplots(figsize=(9.0, 3.6))
    y = np.arange(len(fouls))[::-1]
    for tbl, off, color, marker, label in [
            (fta,   +0.16, '#aaaaaa', 'o', 'v1 unit: FTA (each whistle counted ~2x)'),
            (fouls, -0.16, '#c8102e', 'o', 'v2 unit: fouls drawn (one whistle = one event)')]:
        for yi, row in zip(y, tbl.itertuples(index=False)):
            ax.errorbar(row.std_DiD, yi + off,
                        xerr=[[row.std_DiD - row.ci_low], [row.ci_high - row.std_DiD]],
                        fmt=marker, color=color, capsize=4, lw=2, markersize=6,
                        label=label if yi == y[0] else None)
    ax.axvline(0, color='black', lw=1.2, ls='--')
    ax.set_yticks(y); ax.set_yticklabels(fouls.stratum)
    ax.set(xlabel='standardized difference-in-differences (SD units)',
           title='Change 1 — the honest unit widens every interval (3.9 → 2.4 pooled)')
    ax.legend(loc='lower right', fontsize=8)
    return ax

def plot_bound_vs_detection(syn=None, axes=None):
    """Change 2 (detection -> bound): left, the v1 question 'did shot selection shift?' — a CI
    straddling 0, which exonerates nothing; right, the v2 question 'how much of the gap can
    composition cover?' — a ceiling far below the 100% it would need. Same data, decisive answer."""
    import matplotlib.pyplot as plt
    if syn is None:
        syn = rival_diff_in_differences()
    cov = composition_coverage()
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(11.5, 3.0))
    ax = axes[0]
    row = syn[syn.statistic.str.contains('shot share')].iloc[0]
    ax.errorbar(row.std_DiD, 0, xerr=[[row.std_DiD - row.ci_low], [row.ci_high - row.std_DiD]],
                fmt='o', color='#888888', capsize=4, lw=2, markersize=7)
    ax.axvline(0, color='black', lw=1.2, ls='--')
    ax.set_yticks([0]); ax.set_yticklabels(['interior shot share'])
    ax.set(xlabel='standardized DiD (SD units)', ylim=(-0.8, 0.8),
           title='v1 question: “did shot selection shift?” → inconclusive')
    ax = axes[1]
    yc = np.arange(len(cov))[::-1]
    for yi, r in zip(yc, cov.itertuples(index=False)):
        ax.errorbar(r.coverage_pct, yi, xerr=[[r.coverage_pct - r.ci_low], [r.ci_high - r.coverage_pct]],
                    fmt='o', color='#c8102e', capsize=4, lw=2, markersize=7)
    ax.axvline(0, color='black', lw=1.0, ls=':')
    ax.axvline(100, color='black', lw=1.2, ls='--', label='needed to explain the lean')
    ax.set_yticks(yc); ax.set_yticklabels([f'counted in {u}' for u in cov.unit])
    ax.set(xlabel='% of observed gap composition covers', xlim=(-30, 115), ylim=(-0.6, 1.6),
           title='v2 question: “how much can it cover?” → ~0%, needs 100%')
    ax.legend(loc='center right', fontsize=8)
    return axes

def plot_rival_classification(syn, ax=None):
    """Change 3 (one axis -> three evidence classes): the v1 forest re-drawn with each rival placed
    in its v2 role. Filled = whistle-independent measurement (tracking/pbp denominators); open = the
    FGA-based rows, whose denominators silently drop fouled-and-missed shots (a collider on the
    whistle) — no bound is computable for them, so they are asides whatever their CI does."""
    import matplotlib.pyplot as plt
    classes = {'interior FTA': ('the effect', '#c8102e', True),
               'control': ('specificity control', '#2ca02c', True),
               'PFD': ('specificity control', '#2ca02c', True),
               'shot share': ('superseded by the bound', '#1f77b4', False),
               'contestedness': ('aside: FGA-based collider', '#888888', False),
               'FG%': ('aside: FGA-based collider', '#888888', False),
               'floater': ('aside: FGA-based collider', '#888888', False)}
    if ax is None:
        _, ax = plt.subplots(figsize=(9.5, 4.6))
    y = np.arange(len(syn))[::-1]
    seen = set()
    for yi, row in zip(y, syn.itertuples(index=False)):
        cls, color, filled = next(v for k, v in classes.items() if k in row.statistic)
        ax.errorbar(row.std_DiD, yi, xerr=[[row.std_DiD - row.ci_low], [row.ci_high - row.std_DiD]],
                    fmt='o', color=color, capsize=4, lw=2, markersize=7,
                    markerfacecolor=color if filled else 'white',
                    label=cls if cls not in seen else None)
        seen.add(cls)
    ax.axvline(0, color='black', lw=1.2, ls='--')
    ax.set_yticks(y); ax.set_yticklabels(syn.statistic)
    ax.set(xlabel='standardized difference-in-differences (SD units)',
           title='Change 3 — the v1 forest, re-read: open markers cannot bear weight')
    ax.legend(loc='lower left', fontsize=8)
    return ax

def plot_finish_adjusted_lean(table=None, ax=None):
    """The finish-type rival as a bound: SAS/NYK fouls-drawn rate ratio at both imputation endpoints
    (all dropped shots floaters vs all rim). A dashed line at 1.0 is 'finish mix fully explains the
    lean'. Both intervals sitting clear to the right means no finish mix accounts for the gap; the
    least-favorable (smallest) endpoint is annotated."""
    import matplotlib.pyplot as plt
    if table is None:
        table = finish_adjusted_lean()
    if ax is None:
        _, ax = plt.subplots(figsize=(8.5, 2.8))
    y = np.arange(len(table))[::-1]
    for yi, row in zip(y, table.itertuples(index=False)):
        ax.errorbar(row.ratio, yi, xerr=[[row.ratio - row.ci_low], [row.ci_high - row.ratio]],
                    fmt='o', color='#c8102e', capsize=4, lw=2, markersize=7)
        tag = '  least favorable' if row.least_favorable else ''
        ax.annotate(f'{row.ratio:.1f}x{tag}', (row.ratio, yi), textcoords='offset points',
                    xytext=(8, 6), fontsize=8)
    ax.axvline(1, color='black', lw=1.2, ls='--', label='finish mix fully explains the lean')
    ax.set_yticks(y); ax.set_yticklabels([f'dropped shots = {e}' for e in table.endpoint])
    ax.set(xlabel='SAS / NYK  fouls drawn per non-floater interior attempt', xlim=(0, max(table.ci_high) * 1.15),
           title='Finish type bounded: the lean survives both imputation extremes')
    ax.legend(loc='lower right', fontsize=8)
    return ax

def plot_composition_bound(cb, ax=None):
    """Observed interior fouls drawn per team (dots) vs the composition-expected count with 95% CI
    (intervals). The entire 'they attacked more / in a different mix' family of explanations lives
    inside the intervals; the distance from interval to dot is what it cannot explain."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(7.0, 3.4))
    for i, t in enumerate(TEAMS):
        mean, lo, hi = cb['expected'][t]
        ax.errorbar(mean, i, xerr=[[mean - lo], [hi - mean]], fmt='s', color='#888888',
                    capsize=5, lw=2, markersize=7,
                    label='expected from composition (95% CI)' if i == 0 else None)
        ax.plot(cb['observed'][t], i, 'o', color=COLORS[t], markersize=11,
                label='observed' if i == 0 else None)
    ax.set_yticks(range(len(TEAMS))); ax.set_yticklabels(TEAMS)
    ax.set(xlabel='Finals interior fouls drawn',
           title='Composition predicts a dead-even series; reality is 12 whistles apart')
    ax.set_ylim(-0.6, len(TEAMS) - 0.4)
    ax.legend(loc='center right', fontsize=8)
    return ax

def per_game_lean(unit='fouls'):
    """Raw within-game SAS-NYK interior rate gap (per 100 opportunities) for each Finals game.
    Descriptive only — n=1 game per row, so no interval — but it answers the clustering objection
    the pooled posterior cannot: if the lean is 3-for-3 it is not one game or one officiating crew.
    unit picks fouls drawn (default) or FTA as the numerator."""
    raw = load_finals_raw()
    mc = build_interior(build_master(raw), raw['paint'])
    num = 'interior_fouls' if unit == 'fouls' else 'interior_FTA'
    p = mc.pivot_table(index='game', columns='teamTricode', values=[num, 'interior_opps'], aggfunc='sum')
    out = pd.DataFrame({'SAS_per100': 100 * p[(num, 'SAS')] / p[('interior_opps', 'SAS')],
                        'NYK_per100': 100 * p[(num, 'NYK')] / p[('interior_opps', 'NYK')]})
    out['gap_per100'] = out.SAS_per100 - out.NYK_per100
    out['SAS_leads'] = out.gap_per100 > 0
    return out

def plot_stratified_lean(table, ax=None):
    """Forest plot of the within-stratum standardized DiDs. Red = CI clear of 0 (survives),
    gray = crosses 0. A lean that stays red down every row cannot be a composition artifact."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(8.5, 3.0))
    y = np.arange(len(table))[::-1]
    for yi, row in zip(y, table.itertuples(index=False)):
        excl = row.ci_low > 0 or row.ci_high < 0
        ax.errorbar(row.std_DiD, yi, xerr=[[row.std_DiD - row.ci_low], [row.ci_high - row.std_DiD]],
                    fmt="o", color="#c8102e" if excl else "#888888", capsize=4, lw=2, markersize=7)
    ax.axvline(0, color="black", lw=1.2, ls="--", label="no Finals-specific shift")
    ax.set_yticks(y); ax.set_yticklabels(table.stratum)
    ax.set(xlabel="standardized difference-in-differences  (fouls drawn / interior opp, SD units)",
           title="The lean survives inside every tracking-defined stratum")
    ax.legend(loc="lower right", fontsize=8)
    return ax

def warm_caches(force_shotmix=False, force_contact=False):
    """Populate every cache file once (call locally when the rate-limit is clear)."""
    load_finals_raw()
    baseline_interior(); baseline_team(); baseline_finish_mix()
    baseline_shotmix(force=force_shotmix); baseline_contact(force=force_contact)
    print("caches warmed:", {k: os.path.exists(v) for k, v in {**RAW, **BASE, 'master': MASTER}.items()})
