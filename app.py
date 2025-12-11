"""
Local DFS Simulator — FanDuel (Dark Mode, A1 Lineups, Sharpness, Payout Models, Similarity, Leverage)

Run:   python app.py
Open:  http://127.0.0.1:5000
"""

import os
import io
import math
import tempfile

from flask import Flask, request, render_template_string, send_file
import pandas as pd
import numpy as np
import plotly.graph_objs as go

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB

# Store last sim results for export
LAST_SIM = {
    "res_df": None,
    "lineup_df": None,
    "header": None,
    "lineup_ids": None,
    "per_lineup_finishes": None,
    "sims": None,
    "player_leverage": None,
}

FD_SALARY_CAP = 60000

###############################################################################
# HTML TEMPLATE (Dark theme)
###############################################################################

TEMPLATE = """
<!doctype html>
<html>
<head>
  <title>DFS Simulator — FanDuel (Local)</title>
  <meta charset="utf-8">
  <style>
    :root {
      --bg: #020617;
      --bg-alt: #0b1220;
      --card: #020617;
      --border: #1f2937;
      --text: #e5e7eb;
      --muted: #9ca3af;
      --accent: #38bdf8;
      --accent-soft: rgba(56,189,248,0.15);
      --danger: #f97373;
      --good: #4ade80;
    }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: radial-gradient(circle at top, var(--bg-alt), var(--bg));
      color: var(--text);
    }
    .page { max-width: 1200px; margin: 0 auto; padding: 24px 16px 40px; }
    .card {
      border-radius: 12px;
      border: 1px solid var(--border);
      background: radial-gradient(circle at top left, var(--accent-soft), var(--card));
      padding: 16px 18px 18px;
      margin-bottom: 18px;
      box-shadow: 0 18px 40px rgba(15,23,42,0.85);
    }
    h1, h2, h3 { margin: 0 0 10px; }
    label { font-size: 13px; color: var(--muted); display:block; margin-top:4px; margin-bottom:2px; }
    input[type=file], input[type=number], select {
      width: 100%; padding: 6px 8px; margin-bottom: 8px;
      border-radius: 8px; border: 1px solid #374151;
      background: #020617; color: var(--text); font-size: 13px;
    }
    input[type=submit], .btn {
      border-radius: 999px; border: none;
      padding: 7px 14px; font-size: 13px;
      cursor: pointer;
      background: linear-gradient(90deg, #0ea5e9, #22d3ee);
      color: #020617; font-weight: 600;
      box-shadow: 0 14px 30px rgba(8,47,73,0.8);
      text-decoration: none;
      display: inline-block;
      margin-right: 8px;
      margin-top: 4px;
    }
    input[type=submit]:hover, .btn:hover {
      box-shadow: 0 18px 40px rgba(8,47,73,0.95);
    }
    .row { display:flex; flex-wrap:wrap; gap:16px; }
    .col { flex:1 1 260px; }

    table { border-collapse: collapse; width: 100%; font-size: 12px; }
    th, td {
      padding: 6px 8px;
      border-bottom: 1px solid #1f2937;
      text-align: left;
    }
    th {
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
      position: sticky;
      top: 0;
      background: #020617;
      z-index: 2;
    }
    tr:nth-child(even) { background: rgba(15,23,42,0.7); }
    tr:nth-child(odd) { background: rgba(15,23,42,0.4); }

    .lineup-text {
      font-weight: 600;
      color: var(--accent);
      font-size: 12px;
      white-space: nowrap;
    }

    pre {
      background: #020617;
      border-radius: 8px;
      padding: 8px 10px;
      font-size: 12px;
      border: 1px solid #1f2937;
      white-space: pre-wrap;
    }
  </style>
</head>
<body>
<div class="page">
  <div class="card">
    <h1>DFS Simulator — FanDuel (Local)</h1>
    <p style="color:var(--muted);font-size:13px;">
      Upload projections + lineups. Simulate the field. Compare lineups by ROI, similarity, and leverage.
    </p>
  </div>

  <div class="card">
    <h2>Inputs</h2>
    <form method="post" enctype="multipart/form-data">
      <div class="row">
        <div class="col">
          <label>Mode</label>
          <select name="mode">
            <option value="candidates" {% if mode == 'candidates' %}selected{% endif %}>Candidate lineups</option>
            <option value="entries" {% if mode == 'entries' %}selected{% endif %}>Actual entries</option>
          </select>

          <label>FanDuel Projections CSV</label>
          <input type="file" name="projs" required>

          <label>FanDuel Lineups CSV</label>
          <input type="file" name="lineups" required>

          <label>Simulations</label>
          <input type="number" name="sims" value="{{sims or 10000}}" min="500" max="100000">

          <label>Field size</label>
          <input type="number" name="field_size" value="{{field_size or 1000}}" min="2">

          <label>Your entries (entries mode)</label>
          <input type="number" name="your_entries" value="{{your_entries or 1}}" min="1">
        </div>

        <div class="col">
          <label>Cash cutoff % (paid places)</label>
          <input type="number" name="cash_cutoff" value="{{cash_cutoff or 23}}" min="1" max="50">

          <label>Entry fee ($)</label>
          <input type="number" step="0.01" name="entry_fee" value="{{entry_fee or 7}}">

          <label>Payout model</label>
          <select name="payout_model">
            <option value="flat" {% if payout_model == 'flat' %}selected{% endif %}>Flat among cashers (simple)</option>
            <option value="double_up" {% if payout_model == 'double_up' %}selected{% endif %}>Double-up style</option>
            <option value="gpp_standard" {% if payout_model == 'gpp_standard' %}selected{% endif %}>GPP (FD-like, top heavy approx)</option>
          </select>

          <label>Score distribution</label>
          <select name="dist">
            <option value="lognormal" {% if dist == 'lognormal' %}selected{% endif %}>Lognormal (default)</option>
            <option value="normal" {% if dist == 'normal' %}selected{% endif %}>Normal</option>
          </select>

          <label>Field sharpness (0=soft, 3=sharp)</label>
          <input type="number" name="sharpness" value="{{sharpness or 2}}" min="0" max="3">

          <label>QB ↔ WR/TE correlation</label>
          <input type="number" step="0.01" name="qb_wr_corr" value="{{qb_wr_corr or 0.25}}">

          <label>Game-level correlation</label>
          <input type="number" step="0.01" name="game_corr" value="{{game_corr or 0.12}}">

          <label>DEF vs offense correlation</label>
          <input type="number" step="0.01" name="def_off_corr" value="{{def_off_corr or -0.35}}">

          <br><br>
          <input type="submit" value="Run Sims">
        </div>
      </div>
    </form>
  </div>

  {% if error %}
    <div class="card">
      <h2>Error</h2>
      <pre style="color:var(--danger);">{{error}}</pre>
    </div>
  {% endif %}

  {% if summary %}
    <div class="card">
      <h2>Summary</h2>
      <pre>{{summary}}</pre>

      <div>
        <a class="btn" href="{{csv_url}}">Export per-sim finishes</a>
        {% if export1 %}
          <a class="btn" href="{{export1}}">Top 1 lineup (FD CSV)</a>
          <a class="btn" href="{{export3}}">Top 3 lineups</a>
          <a class="btn" href="{{export5}}">Top 5 lineups</a>
          <a class="btn" href="{{export_all}}">All lineup results</a>
          {% if export_leverage %}
            <a class="btn" href="{{export_leverage}}">Player leverage CSV</a>
          {% endif %}
        {% endif %}
      </div>
    </div>

    <div class="card">
      <h2>Lineup Leaderboard</h2>
      {{table|safe}}
    </div>

    <div class="card">
      <h2>Score Distribution — Best ROI lineup</h2>
      <div id="plot">{{plot_div|safe}}</div>
    </div>
  {% endif %}
</div>
</body>
</html>
"""

###############################################################################
# Utility helpers
###############################################################################

def read_csv_stream(stream):
    stream.seek(0)
    return pd.read_csv(stream)

def normalize_name(s: str) -> str:
    if pd.isna(s):
        return ""
    s = str(s)
    s = s.replace("’", "'").replace("`", "'")
    s = s.replace(".", "")
    return s.strip().lower()

def short_name(full: str) -> str:
    """Jacoby Brissett -> J. Brissett"""
    if not isinstance(full, str) or full.strip() == "":
        return ""
    parts = full.strip().split()
    if len(parts) == 1:
        return parts[0]
    first = parts[0]
    last = parts[-1]
    if last.lower() in ("jr", "jr.", "sr", "sr.", "ii", "iii", "iv", "v"):
        last = parts[-2]
    return f"{first[0]}. {last}"

###############################################################################
# Projection mapping / pool
###############################################################################

def map_proj_columns(df: pd.DataFrame):
    colmap = {}
    # player name
    for c in df.columns:
        if c.lower() in ("name", "player", "player name"):
            colmap["player_name"] = c
            break
    if "player_name" not in colmap:
        colmap["player_name"] = df.columns[0]

    # STRICT: use ProjPts if present
    for c in df.columns:
        if c.lower() == "projpts":
            colmap["projection"] = c
            break

    # Fallbacks: any column with "proj" (but not ownership)
    if "projection" not in colmap:
        for c in df.columns:
            lc = c.lower().replace(" ", "")
            if "proj" in lc and "own" not in lc:
                colmap["projection"] = c
                break

    # Final fallback: first numeric column that isn't the name col
    if "projection" not in colmap:
        for c in df.columns:
            if c != colmap["player_name"] and pd.api.types.is_numeric_dtype(df[c]):
                colmap["projection"] = c
                break

    # Optional other columns
    for c in df.columns:
        lc = c.lower()
        if "flr" in lc or "floor" in lc:
            colmap["floor"] = c
        if "ceil" in lc or "ceiling" in lc:
            colmap["ceiling"] = c
        if "own" in lc:
            colmap["ownership"] = c
        if lc in ("pos", "position"):
            colmap["position"] = c
        if lc == "team":
            colmap["team"] = c
        if lc in ("opp", "opponent"):
            colmap["opp"] = c
        if "$" in lc or "salary" in lc:
            colmap["salary"] = c

    return colmap

def derive_sigma_from_row(row, proj_col, floor_col=None, ceil_col=None):
    try:
        proj = float(row[proj_col])
    except Exception:
        proj = 0.0

    if floor_col and ceil_col:
        try:
            f = float(row[floor_col])
            c = float(row[ceil_col])
            return max((c - f) / 4.0, 0.5)
        except Exception:
            pass

    return max(0.25 * abs(proj), 1.0)

def build_projection_pool(proj_df: pd.DataFrame) -> pd.DataFrame:
    cmap = map_proj_columns(proj_df)
    namecol = cmap["player_name"]
    projcol = cmap["projection"]
    floorcol = cmap.get("floor")
    ceilcol = cmap.get("ceiling")
    owncol = cmap.get("ownership")
    poscol = cmap.get("position")
    teamcol = cmap.get("team")
    oppcol = cmap.get("opp")
    salcol = cmap.get("salary")

    df = proj_df.copy()
    df["player_name_raw"] = df[namecol]
    df["player_key"] = df[namecol].apply(normalize_name)
    df["projection"] = pd.to_numeric(df[projcol], errors="coerce").fillna(0.0)
    df["sigma"] = df.apply(lambda r: derive_sigma_from_row(r, projcol, floorcol, ceilcol), axis=1)

    if owncol:
        df["ownership"] = pd.to_numeric(df[owncol], errors="coerce").fillna(1.0)
        df["ownership"] = df["ownership"].apply(lambda v: v/100.0 if v > 1.0 else v)
    else:
        df["ownership"] = 0.01

    df["position"] = df[poscol].astype(str) if poscol else ""
    df["team"] = df[teamcol].astype(str) if teamcol else ""
    df["opp"] = df[oppcol].astype(str) if oppcol else ""
    df["salary"] = pd.to_numeric(df[salcol], errors="coerce").fillna(0).astype(int) if salcol else 0

    df = df.drop_duplicates(subset=["player_key"]).reset_index(drop=True)
    return df

###############################################################################
# Lineup parser (FanDuel export)
###############################################################################

FD_HEADER = ["QB","RB","RB","WR","WR","WR","TE","FLEX","DEF"]

def extract_player_name_from_cell(cell: str) -> str:
    if cell is None:
        return ""
    s = str(cell).strip()
    if ":" in s:
        return s.split(":", 1)[1].strip()
    if "-" in s:
        return s.split("-", 1)[1].strip()
    return s.strip()

def parse_lineups_file(df: pd.DataFrame):
    raw_cols = list(df.columns)
    base_header = [c.split(".")[0] for c in raw_cols]

    if base_header == FD_HEADER:
        rows = []
        for i, row in df.iterrows():
            for col in raw_cols:
                name = extract_player_name_from_cell(row[col])
                if name:
                    rows.append({"lineup_id": i, "player_name": name})
        out = pd.DataFrame(rows)
        out["player_key"] = out["player_name"].apply(normalize_name)
        return out, raw_cols

    # fallback: treat first column as entire lineup string
    col = raw_cols[0]
    rows = []
    for i, row in df.iterrows():
        parts = str(row[col]).split(",")
        for p in parts:
            p = p.strip()
            if ":" in p:
                name = p.split(":", 1)[1].strip()
            elif "-" in p:
                name = p.split("-", 1)[1].strip()
            else:
                name = p
            rows.append({"lineup_id": i, "player_name": name})
    out = pd.DataFrame(rows)
    out["player_key"] = out["player_name"].apply(normalize_name)
    return out, [col]

###############################################################################
# Covariance & sampling
###############################################################################

def construct_covariance_matrix(proj_df, qb_wr=0.25, game_corr=0.12, def_off=-0.35, same_team=0.08):
    n = len(proj_df)
    means = proj_df["projection"].values.astype(float)
    sigmas = proj_df["sigma"].values.astype(float)
    corr = np.eye(n)

    teams = proj_df["team"].astype(str).str.upper().tolist()
    pos = proj_df["position"].astype(str).str.upper().tolist()
    games = (proj_df["team"].astype(str) + "_" + proj_df["opp"].astype(str)).tolist()

    for i in range(n):
        for j in range(i+1, n):
            rho = 0.0
            if teams[i] and teams[i] == teams[j]:
                rho += same_team
            if games[i] and games[i] == games[j]:
                rho += game_corr
            if pos[i].startswith("Q") and pos[j].startswith(("W","T")) and teams[i] == teams[j]:
                rho += qb_wr
            if pos[j].startswith("Q") and pos[i].startswith(("W","T")) and teams[i] == teams[j]:
                rho += qb_wr
            if pos[i].startswith("D") and not pos[j].startswith("D") and games[i] == games[j] and teams[i] != teams[j]:
                rho += def_off
            if pos[j].startswith("D") and not pos[i].startswith("D") and games[i] == games[j] and teams[i] != teams[j]:
                rho += def_off

            rho = max(-0.9, min(0.9, rho))
            corr[i, j] = rho
            corr[j, i] = rho

    cov = np.outer(sigmas, sigmas) * corr

    eps = 1e-6
    try:
        np.linalg.cholesky(cov + eps*np.eye(n))
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals[eigvals < 1e-6] = 1e-6
        cov = eigvecs @ np.diag(eigvals) @ eigvecs.T

    return means, cov

def sample_scores(means, cov, sims=10000, dist="lognormal"):
    rng = np.random.default_rng()
    if dist == "normal":
        draws = rng.multivariate_normal(mean=means, cov=cov, size=sims)
        return np.clip(draws, 0.0, None)

    var = np.diag(cov).copy()
    var[var < 1e-6] = 1e-6
    mu_log = np.log(np.maximum(means, 1e-3)) - 0.5*np.log(1.0 + var/(means**2 + 1e-9))
    sigma_log = np.sqrt(np.log(1.0 + var/(means**2 + 1e-9)))

    logcov = np.zeros_like(cov)
    for i in range(len(means)):
        for j in range(len(means)):
            denom = math.exp(mu_log[i] + mu_log[j] + 0.5*(sigma_log[i]**2 + sigma_log[j]**2))
            if denom <= 0:
                logcov[i,j] = 0.0
            else:
                val = cov[i,j]/denom + 1.0
                val = max(1e-6, val)
                logcov[i,j] = math.log(val)

    try:
        np.linalg.cholesky(logcov + 1e-6*np.eye(len(means)))
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(logcov)
        eigvals[eigvals < 1e-6] = 1e-6
        logcov = eigvecs @ np.diag(eigvals) @ eigvecs.T

    Z = rng.multivariate_normal(mean=mu_log, cov=logcov, size=sims)
    return np.exp(Z)

###############################################################################
# Opponent field generation with sharpness
###############################################################################

def make_sample_weights(df, sharpness: float):
    own = df["ownership"].values + 0.001
    proj = np.maximum(df["projection"].values, 0.1)
    sharpness = max(0.0, min(3.0, sharpness))

    if sharpness <= 0.0:
        # Soft field: mostly projection-based, flatter ownership
        w = proj
    else:
        alpha = 1.0 + sharpness        # ownership exponent
        beta = 0.5 + 0.5*sharpness     # projection exponent
        w = (own ** alpha) * (proj ** beta)
    return w

def generate_one_random_fd_lineup(proj_df, sharpness=2.0, salary_cap=FD_SALARY_CAP):
    rng = np.random.default_rng()
    players = proj_df

    qb_pool = players[players["position"].str.upper().str.startswith("Q")]
    rb_pool = players[players["position"].str.upper().str.startswith("R")]
    wr_pool = players[players["position"].str.upper().str.startswith("W")]
    te_pool = players[players["position"].str.upper().str.startswith("T")]
    dst_pool = players[players["position"].str.upper().str.startswith("D")]

    if qb_pool.empty or rb_pool.empty or wr_pool.empty or dst_pool.empty:
        return None

    for _ in range(3000):
        chosen = []
        total = 0

        qb = qb_pool.sample(weights=make_sample_weights(qb_pool, sharpness)).iloc[0]
        chosen.append(qb); total += int(qb["salary"])

        if len(rb_pool) < 2 or len(wr_pool) < 3:
            return None

        rbs = rb_pool.sample(n=2, replace=False, weights=make_sample_weights(rb_pool, sharpness))
        wrs = wr_pool.sample(n=3, replace=False, weights=make_sample_weights(wr_pool, sharpness))
        for _, p in rbs.iterrows():
            chosen.append(p); total += int(p["salary"])
        for _, p in wrs.iterrows():
            chosen.append(p); total += int(p["salary"])

        te_pool_use = te_pool if not te_pool.empty else wr_pool
        te = te_pool_use.sample(weights=make_sample_weights(te_pool_use, sharpness)).iloc[0]
        chosen.append(te); total += int(te["salary"])

        already = set(c["player_key"] for c in chosen)
        flex_pool = players[players["position"].str.upper().str.startswith(("R","W","T"))]
        flex_pool = flex_pool[~flex_pool["player_key"].isin(already)]
        if flex_pool.empty:
            continue
        flex = flex_pool.sample(weights=make_sample_weights(flex_pool, sharpness)).iloc[0]
        chosen.append(flex); total += int(flex["salary"])

        dst = dst_pool.sample(weights=make_sample_weights(dst_pool, sharpness)).iloc[0]
        chosen.append(dst); total += int(dst["salary"])

        if total <= salary_cap:
            return [c["player_key"] for c in chosen]

    return None

def generate_opponent_field(proj_df, n_opponents, sharpness=2.0, salary_cap=FD_SALARY_CAP):
    out = []
    tries = 0
    while len(out) < n_opponents and tries < n_opponents * 40:
        tries += 1
        lu = generate_one_random_fd_lineup(proj_df, sharpness=sharpness, salary_cap=salary_cap)
        if lu and lu not in out:
            out.append(lu)
    return out

def score_lineups_from_player_sims(player_sims, lineup_player_indices):
    sims = player_sims.shape[0]
    n_lineups = len(lineup_player_indices)
    out = np.zeros((sims, n_lineups))
    for j, idxs in enumerate(lineup_player_indices):
        if len(idxs) == 0:
            continue
        out[:, j] = player_sims[:, idxs].sum(axis=1)
    return out

###############################################################################
# Payout modeling
###############################################################################

def build_payout_vector(field_size, entry_fee, cash_cutoff_pct, payout_model):
    prizepool = field_size * entry_fee
    payouts = np.zeros(field_size + 1)  # 1-based indexing
    n_paid = max(1, math.ceil(cash_cutoff_pct/100.0 * field_size))

    if payout_model == "flat":
        per = prizepool / n_paid
        payouts[1:n_paid+1] = per
        return payouts

    if payout_model == "double_up":
        raw = np.full(n_paid, 2.0 * entry_fee)
        if raw.sum() > prizepool:
            raw *= prizepool / raw.sum()
        payouts[1:n_paid+1] = raw
        return payouts

    if payout_model == "gpp_standard":
        ranks = np.arange(1, n_paid+1)
        weights = 1.0 / np.sqrt(ranks)
        raw = weights / weights.sum() * prizepool
        min_cash = 1.5 * entry_fee
        raw = np.maximum(raw, min_cash)
        raw *= prizepool / raw.sum()
        payouts[1:n_paid+1] = raw
        return payouts

    return payouts

###############################################################################
# Flask routes
###############################################################################

@app.route("/", methods=["GET", "POST"])
def index():
    global LAST_SIM
    error = None
    summary = None
    table_html = None
    plot_div = None
    csv_url = None
    export1 = export3 = export5 = export_all = export_leverage = None

    ui_defaults = {
        "mode": "candidates",
        "sims": 10000,
        "field_size": 1000,
        "your_entries": 1,
        "cash_cutoff": 23,
        "entry_fee": 7,
        "dist": "lognormal",
        "payout_model": "gpp_standard",
        "sharpness": 2,
        "qb_wr_corr": 0.25,
        "game_corr": 0.12,
        "def_off_corr": -0.35,
    }

    if request.method == "POST":
        try:
            mode = request.form.get("mode", "candidates")
            sims = int(request.form.get("sims", 10000))
            field_size = int(request.form.get("field_size", 1000))
            your_entries = int(request.form.get("your_entries", 1))
            cash_cutoff = float(request.form.get("cash_cutoff", 23))
            entry_fee = float(request.form.get("entry_fee", 7))
            dist = request.form.get("dist", "lognormal")
            payout_model = request.form.get("payout_model", "gpp_standard")
            sharpness = float(request.form.get("sharpness", 2))
            qb_wr_corr = float(request.form.get("qb_wr_corr", 0.25))
            game_corr = float(request.form.get("game_corr", 0.12))
            def_off_corr = float(request.form.get("def_off_corr", -0.35))

            ui_defaults.update({
                "mode": mode,
                "sims": sims,
                "field_size": field_size,
                "your_entries": your_entries,
                "cash_cutoff": cash_cutoff,
                "entry_fee": entry_fee,
                "dist": dist,
                "payout_model": payout_model,
                "sharpness": sharpness,
                "qb_wr_corr": qb_wr_corr,
                "game_corr": game_corr,
                "def_off_corr": def_off_corr,
            })

            projs_f = request.files.get("projs")
            lines_f = request.files.get("lineups")
            if not projs_f or not lines_f:
                raise ValueError("Both projections and lineups CSV files are required.")

            proj_df = read_csv_stream(projs_f.stream)
            raw_lineups_df = read_csv_stream(lines_f.stream)

            proj_pool = build_projection_pool(proj_df)
            lineup_parsed, header = parse_lineups_file(raw_lineups_df)

            merged = lineup_parsed.merge(proj_pool[["player_key"]], on="player_key", how="left", indicator=True)
            missing = merged[merged["_merge"] == "left_only"]["player_name"].unique().tolist()
            if missing:
                raise ValueError(
                    "These players from the lineup file were NOT found in projections (showing up to 12):\n"
                    + "\n".join(missing[:12])
                    + "\n\nCheck slate / projection file."
                )

            means, cov = construct_covariance_matrix(
                proj_pool,
                qb_wr=qb_wr_corr,
                game_corr=game_corr,
                def_off=def_off_corr,
                same_team=0.08,
            )
            player_sims = sample_scores(means, cov, sims=sims, dist=dist)

            key_to_idx = {k: i for i, k in enumerate(proj_pool["player_key"].tolist())}
            lineup_ids = []
            lineup_indices = []
            for lid, group in lineup_parsed.groupby("lineup_id"):
                keys = group["player_key"].tolist()
                idxs = [key_to_idx[k] for k in keys]
                lineup_ids.append(lid)
                lineup_indices.append(idxs)

            n_lineups = len(lineup_ids)
            if n_lineups == 0:
                raise ValueError("No lineups parsed from lineup CSV.")

            if mode == "candidates":
                your_entries_effective = n_lineups
            else:
                your_entries_effective = your_entries

            if field_size < your_entries_effective:
                field_size = your_entries_effective

            your_scores = score_lineups_from_player_sims(player_sims, lineup_indices)

            n_opponents = max(0, field_size - your_entries_effective)
            opponents = generate_opponent_field(proj_pool, n_opponents, sharpness=sharpness)
            opp_indices = []
            for opp in opponents:
                idxs = [key_to_idx.get(k) for k in opp if k in key_to_idx]
                idxs = [i for i in idxs if i is not None]
                opp_indices.append(idxs)
            if opp_indices:
                opp_scores = score_lineups_from_player_sims(player_sims, opp_indices)
            else:
                opp_scores = np.zeros((sims, 0))

            combined = np.hstack([your_scores, opp_scores]) if opp_scores.shape[1] > 0 else your_scores
            n_total = combined.shape[1]
            ranks = np.argsort(np.argsort(-combined, axis=1), axis=1) + 1
            your_rank_matrix = ranks[:, :your_scores.shape[1]]

            payouts = build_payout_vector(field_size, entry_fee, cash_cutoff, payout_model)

            results = []
            per_lineup_finishes = {}
            id_to_players = {}

            for i, lid in enumerate(lineup_ids):
                finishes = your_rank_matrix[:, i]
                per_lineup_finishes[lid] = finishes.tolist()

                mean_finish = finishes.mean()
                n_paid = (payouts[1:] > 0).sum()
                cash_cutoff_place = n_paid if n_paid > 0 else math.ceil(cash_cutoff/100.0 * n_total)
                cash_pct = float((finishes <= cash_cutoff_place).mean() * 100.0)
                top_1_place = max(1, math.ceil(0.01 * n_total))
                top_01_place = max(1, math.ceil(0.001 * n_total))
                top1 = float((finishes <= top_1_place).mean() * 100.0)
                top01 = float((finishes <= top_01_place).mean() * 100.0)

                payout_for_this = payouts[np.clip(finishes, 0, field_size)]
                exp_payout = float(payout_for_this.mean())
                roi = (exp_payout - entry_fee) / entry_fee if entry_fee > 0 else 0.0

                mean_score = float(your_scores[:, i].mean())
                sd_score = float(your_scores[:, i].std())

                lid_group = lineup_parsed[lineup_parsed["lineup_id"] == lid]
                lineup_names = [short_name(p) for p in lid_group["player_name"]]
                lineup_display = " | ".join(lineup_names)
                id_to_players[lid] = lid_group["player_key"].tolist()

                results.append({
                    "lineup": lineup_display,
                    "lineup_id": lid,
                    "mean_score": mean_score,
                    "sd_score": sd_score,
                    "mean_finish": float(mean_finish),
                    "cash_pct": cash_pct,
                    "top_1pct_pct": top1,
                    "top_0.1pct_pct": top01,
                    "expected_payout": exp_payout,
                    "ROI_pct": float(roi * 100.0),
                })

            res_df = pd.DataFrame(results)

            # Similarity metrics (overlap / 9)
            sim_rows = []
            for lid_i in lineup_ids:
                players_i = set(id_to_players[lid_i])
                sims_list = []
                for lid_j in lineup_ids:
                    if lid_i == lid_j:
                        continue
                    players_j = set(id_to_players[lid_j])
                    overlap = len(players_i & players_j) / 9.0
                    sims_list.append(overlap)
                if sims_list:
                    avg_sim = float(np.mean(sims_list) * 100.0)
                    max_sim = float(np.max(sims_list) * 100.0)
                else:
                    avg_sim = max_sim = 0.0
                sim_rows.append({
                    "lineup_id": lid_i,
                    "avg_sim_pct": avg_sim,
                    "max_sim_pct": max_sim,
                })
            sim_df = pd.DataFrame(sim_rows)

            res_df = res_df.merge(sim_df, on="lineup_id")
            res_df = res_df.sort_values(by="ROI_pct", ascending=False).reset_index(drop=True)

            # Player leverage
            roi_by_lid = {row["lineup_id"]: row["ROI_pct"] for _, row in res_df.iterrows()}
            overall_mean_roi = float(res_df["ROI_pct"].mean())
            name_by_key = dict(zip(proj_pool["player_key"], proj_pool["player_name_raw"]))

            player_map = {}
            total_lineups = len(lineup_ids)
            for lid, players in id_to_players.items():
                roi_val = roi_by_lid[lid]
                for k in set(players):
                    if k not in player_map:
                        player_map[k] = {"name": name_by_key.get(k, k), "count": 0, "sum_roi": 0.0}
                    player_map[k]["count"] += 1
                    player_map[k]["sum_roi"] += roi_val

            player_rows = []
            for k, d in player_map.items():
                cnt = d["count"]
                avg_roi = d["sum_roi"] / cnt
                exposure = cnt / total_lineups * 100.0
                leverage = avg_roi - overall_mean_roi
                player_rows.append({
                    "Player": d["name"],
                    "Exposure%": exposure,
                    "AvgROI%": avg_roi,
                    "Leverage%": leverage,
                })
            player_leverage_df = pd.DataFrame(player_rows)
            player_leverage_df.sort_values(by="Leverage%", ascending=False, inplace=True)

            # Save for exports
            LAST_SIM = {
                "res_df": res_df.copy(),
                "lineup_df": raw_lineups_df.copy(),
                "header": header,
                "lineup_ids": lineup_ids,
                "per_lineup_finishes": per_lineup_finishes,
                "sims": sims,
                "player_leverage": player_leverage_df.copy(),
            }

            # Per-sim finishes export
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv", prefix="dfs_sim_")
            rows = []
            for sim_i in range(sims):
                for lid in lineup_ids:
                    rows.append({
                        "sim": sim_i + 1,
                        "lineup_id": lid,
                        "finish": int(per_lineup_finishes[lid][sim_i]),
                    })
            export_df = pd.DataFrame(rows)
            export_df.to_csv(tmp.name, index=False)
            csv_url = "/download/" + os.path.basename(tmp.name)

            # Plot best lineup distribution
            best_row = res_df.iloc[0]
            best_lid = best_row["lineup_id"]
            best_idx = lineup_ids.index(best_lid)
            best_scores = your_scores[:, best_idx]

            hist = go.Histogram(x=best_scores, nbinsx=60, name="Scores")
            layout = go.Layout(
                paper_bgcolor="#020617",
                plot_bgcolor="#020617",
                font=dict(color="#e5e7eb"),
                xaxis=dict(title="Score", gridcolor="#1f2937"),
                yaxis=dict(title="Count", gridcolor="#1f2937"),
                title=f"Score distribution — lineup {best_lid}",
            )
            fig = go.Figure(data=[hist], layout=layout)
            plot_div = fig.to_html(full_html=False, include_plotlyjs="cdn")

            # Summary text: correlations, sharpness, leverage highlights
            most_sim_pair = ""
            if len(res_df) > 1:
                max_pair_sim = 0.0
                lid_list = lineup_ids
                for i in range(len(lid_list)):
                    for j in range(i+1, len(lid_list)):
                        a = set(id_to_players[lid_list[i]])
                        b = set(id_to_players[lid_list[j]])
                        sim_val = len(a & b)/9.0
                        if sim_val > max_pair_sim:
                            max_pair_sim = sim_val
                most_sim_pair = f"Most similar pair of lineups share {max_pair_sim*100.0:.1f}% of players."

            top_pos = player_leverage_df.head(3)
            bot_neg = player_leverage_df.tail(3).sort_values(by="Leverage%")
            lev_lines = []
            if not top_pos.empty:
                lev_lines.append("Top positive leverage players:")
                for _, r in top_pos.iterrows():
                    lev_lines.append(f"  + {r['Player']}: Leverage {r['Leverage%']:.1f}% (Exposure {r['Exposure%']:.1f}%)")
            if not bot_neg.empty:
                lev_lines.append("Top negative leverage players:")
                for _, r in bot_neg.iterrows():
                    lev_lines.append(f"  - {r['Player']}: Leverage {r['Leverage%']:.1f}% (Exposure {r['Exposure%']:.1f}%)")

            summary_lines = [
                f"Mode: {mode}",
                f"Simulations: {sims}",
                f"Field size: {field_size}",
                f"Your effective entries: {your_entries_effective}",
                f"Opponent lineups generated: {len(opponents)}",
                f"Entry fee: ${entry_fee:.2f}",
                f"Payout model: {payout_model}",
                f"Cash cutoff: top {cash_cutoff:.1f}%",
                "",
                f"Distribution: {dist}",
                f"Field sharpness: {sharpness:.1f} (0=soft, 3=sharp)",
                f"Correlations: QB↔WR={qb_wr_corr}, game={game_corr}, DEF vs offense={def_off_corr}",
                "",
                most_sim_pair,
                "",
            ] + lev_lines

            summary = "\n".join(summary_lines)

            # Table formatting
            df_display = res_df.copy()
            df_display.rename(columns={
                "lineup": "Lineup",
                "mean_score": "MeanScore",
                "sd_score": "StdDev",
                "mean_finish": "MeanFinish",
                "cash_pct": "Cash%",
                "top_1pct_pct": "Top1%",
                "top_0.1pct_pct": "Top0.1%",
                "expected_payout": "ExpPayout",
                "ROI_pct": "ROI%",
                "avg_sim_pct": "AvgSim%",
                "max_sim_pct": "MaxSim%",
            }, inplace=True)

            if "lineup_id" in df_display.columns:
                df_display.drop(columns=["lineup_id"], inplace=True)

            for col in ["MeanScore", "StdDev", "MeanFinish", "Cash%", "Top1%", "Top0.1%", "ExpPayout", "ROI%", "AvgSim%", "MaxSim%"]:
                if col in df_display.columns:
                    if col == "ExpPayout":
                        df_display[col] = df_display[col].map(lambda x: f"{x:.2f}")
                    elif col in ("MeanScore", "StdDev", "MeanFinish"):
                        df_display[col] = df_display[col].map(lambda x: f"{x:.1f}")
                    else:
                        df_display[col] = df_display[col].map(lambda x: f"{x:.2f}")

            table_html = df_display.to_html(index=False, classes="leaderboard", escape=False)

            export1 = "/export_top/1"
            export3 = "/export_top/3"
            export5 = "/export_top/5"
            export_all = "/export_results"
            export_leverage = "/export_leverage"

        except Exception as e:
            error = str(e)

    return render_template_string(
        TEMPLATE,
        error=error,
        summary=summary,
        table=table_html,
        plot_div=plot_div,
        csv_url=csv_url,
        export1=export1,
        export3=export3,
        export5=export5,
        export_all=export_all,
        export_leverage=export_leverage,
        **ui_defaults
    )

@app.route("/download/<name>")
def download(name):
    folder = tempfile.gettempdir()
    path = os.path.join(folder, name)
    if os.path.exists(path):
        return send_file(path, as_attachment=True)
    return "File not found", 404

@app.route("/export_top/<int:n>")
def export_top(n):
    global LAST_SIM
    if LAST_SIM["res_df"] is None:
        return "No simulation results available.", 400

    res_df = LAST_SIM["res_df"]
    lineup_df = LAST_SIM["lineup_df"]
    header = LAST_SIM["header"]

    top = res_df.sort_values(by="ROI_pct", ascending=False).head(n)
    lineup_ids = top["lineup_id"].tolist()

    output = io.StringIO()
    output.write(",".join(header) + "\n")
    for lid in lineup_ids:
        row = lineup_df.iloc[lid]
        vals = [str(row[h]) for h in header]
        output.write(",".join(vals) + "\n")
    output.seek(0)

    return send_file(
        io.BytesIO(output.getvalue().encode("utf-8")),
        as_attachment=True,
        download_name=f"top_{n}_lineups_fd.csv",
        mimetype="text/csv",
    )

@app.route("/export_results")
def export_results():
    global LAST_SIM
    if LAST_SIM["res_df"] is None:
        return "No simulation results available.", 400
    res_df = LAST_SIM["res_df"]
    output = io.StringIO()
    res_df.to_csv(output, index=False)
    output.seek(0)
    return send_file(
        io.BytesIO(output.getvalue().encode("utf-8")),
        as_attachment=True,
        download_name="lineup_results.csv",
        mimetype="text/csv",
    )

@app.route("/export_leverage")
def export_leverage():
    global LAST_SIM
    if LAST_SIM["player_leverage"] is None:
        return "No simulation results available.", 400
    df = LAST_SIM["player_leverage"]
    output = io.StringIO()
    df.to_csv(output, index=False)
    output.seek(0)
    return send_file(
        io.BytesIO(output.getvalue().encode("utf-8")),
        as_attachment=True,
        download_name="player_leverage.csv",
        mimetype="text/csv",
    )

if __name__ == "__main__":
    port = 5000
    print(f"Starting DFS simulator on http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
