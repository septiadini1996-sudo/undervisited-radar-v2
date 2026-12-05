"""Undervisited Radar v2: rank the Roblox games under 25k visits most likely to
pass 100k visits within 30 days.

Method: a hand-built gradient-boosted model (logistic loss, depth-3 trees)
over 24 per-game features, most of them kind-invariant (growth relative to
the platform drift and to the week's own median game, and a 30-day projection
against the visits still needed), plus a dead-week gate (platform drifting
down while the typical eligible game is flat means nobody breaks out: answer
empty) and a per-pick confidence gate that sets the list length relative to
the best pick. No name, creator, id or date is ever used as a signal.
"""
import json
import math
import os

N_FEATURES = 24
TARGET = 100000.0
ELIGIBLE = 25000


def _log1p_ratio(a, b):
    return math.log((a + 30.0) / (b + 30.0))


def _slope(xs):
    """OLS slope of log(x + 1) against day index."""
    n = len(xs)
    if n < 2:
        return 0.0
    ys = [math.log(v + 1.0) for v in xs]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        dx = i - mx
        num += dx * (y - my)
        den += dx * dx
    return num / den if den else 0.0


def platform_series(games):
    """Daily totals of the established games (>= 25k visits): the platform
    drift signal. Established games are the bulk of platform traffic and are
    never themselves picks, so this is not contaminated by breakout growth."""
    est = [g for g in games if g.get("visits", 0) >= ELIGIBLE]
    pool = est if est else games
    n = len(pool[0]["daily_visits"]) if pool else 0
    totals = [0.0] * n
    for g in pool:
        d = g["daily_visits"]
        for i in range(n):
            totals[i] += d[i]
    return totals


def extract_features(game, plat, med_slope, med_cover):
    """24 features for one game. plat is the platform daily totals;
    med_slope / med_cover are the medians of the eligible games' growth
    slope and log-cover in this snapshot, so growth is judged against the
    week's own peers and the model transfers across week kinds."""
    d = [float(v) for v in game["daily_visits"]]
    n = len(d)
    visits = float(game["visits"])
    fav = float(game.get("favorites", 0))
    sess = float(game.get("avg_session_min", 0.0))
    dsr = float(game.get("days_since_release", 1))
    half = max(1, n // 2)

    last1 = d[-1]
    last3 = sum(d[-3:]) / 3.0
    last7 = sum(d[-7:]) / 7.0 if n >= 7 else sum(d) / n
    first3 = sum(d[:3]) / 3.0
    first7 = sum(d[:half]) / half
    mean_all = sum(d) / n
    slope = _slope(d)
    plat_slope = _slope(plat)
    plat_first = sum(plat[:half])
    plat_last = sum(plat[half:])
    plat_drift = math.log((plat_last + 1.0) / (plat_first + 1.0))

    spike = max(d) / (mean_all + 1.0)
    fade = (max(d[:half]) + 1.0) / (last3 + 1.0)
    peak_pos = (max(range(n), key=lambda i: d[i]) / (n - 1)) if n > 1 else 0.0
    zero_frac = sum(1 for v in d if v == 0) / n
    prev3 = sum(d[-6:-3]) / 3.0 if n >= 6 else first3
    accel = (last3 - prev3) / (prev3 + 10.0)
    var = sum((v - mean_all) ** 2 for v in d) / n
    cv = math.sqrt(var) / (mean_all + 1.0)

    need_rate = (TARGET - visits) / 30.0
    cover = last3 / need_rate if need_rate > 0 else last3
    log_cover = math.log10(cover + 0.01)
    g = slope
    if g < 0.0:
        g = 0.0
    if g > 0.25:
        g = 0.25
    if g > 1e-3:
        proj30 = last3 * (((1.0 + g) ** 30 - 1.0) / g)
    else:
        proj30 = last3 * 30.0
    proj_total = (visits + proj30) / TARGET

    feats = [
        math.log10(visits + 1.0),                    # 0 total visits
        math.log10(last1 + 1.0),                     # 1 last-day visits
        math.log10(last3 + 1.0),                     # 2 last-3-day mean
        math.log10(last7 + 1.0),                     # 3 last-7-day mean
        slope,                                       # 4 daily log-growth slope
        slope - plat_slope,                          # 5 excess slope vs platform
        _log1p_ratio(sum(d[-3:]), sum(d[:3])),       # 6 recent vs early (3d)
        _log1p_ratio(sum(d[-7:]) if n >= 7 else sum(d),
                     sum(d[:7]) if n >= 7 else sum(d)),  # 7 recent vs early (7d)
        spike,                                       # 8 one-day spike vs mean level
        fade,                                        # 9 early peak vs recent level
        peak_pos,                                    # 10 where the peak sits
        zero_frac,                                   # 11 share of zero days
        fav / visits if visits > 0 else 0.0,         # 12 favorites share
        sess,                                        # 13 avg session minutes
        math.log10(dsr),                             # 14 log days since release
        1.0 if dsr < 14 else 0.0,                    # 15 new launch flag
        log_cover,                                   # 16 recent level vs needed rate
        math.log10(proj_total) if proj_total > 0 else -3.0,  # 17 projected total / 100k
        accel,                                       # 18 recent acceleration
        cv,                                          # 19 daily volatility
        plat_drift,                                  # 20 platform drift (snapshot)
        plat_slope,                                  # 21 platform slope (snapshot)
        slope - med_slope,                           # 22 growth vs the week's median game
        log_cover - med_cover,                       # 23 level-vs-need vs the week's median
    ]
    return feats


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _tree_predict(tree, feats):
    node = 0
    while True:
        f, thr, left, right, val = tree[node]
        if f < 0:
            return val
        node = left if feats[f] <= thr else right


def predict_proba(feats, model):
    total = model["base"]
    lr = model["lr"]
    for tree in model["trees"]:
        total += lr * _tree_predict(tree, feats)
    return sigmoid(total)


def load_model():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "weights.json")
    if not os.path.exists(path):
        path = os.path.join(os.getcwd(), "weights.json")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _median_of(vals):
    s = sorted(vals)
    return s[len(s) // 2] if s else 0.0


def score_snapshot(snapshot, model):
    """Score every eligible game. Returns (dead_week, [(p, id), ...] sorted
    best first). The policy (list length) is applied by rank_snapshot."""
    games = snapshot.get("games", [])
    elig = [g for g in games if g.get("visits", 0) < ELIGIBLE]
    if not elig:
        return False, []
    plat = platform_series(games)
    half = max(1, len(plat) // 2)
    plat_drift = math.log((sum(plat[half:]) + 1.0) / (sum(plat[:half]) + 1.0))
    slopes = [_slope([float(v) for v in g["daily_visits"]]) for g in elig]
    med_slope = _median_of(slopes)
    # Dead-week gate: the platform drifts down AND the typical eligible game
    # is not growing. In the 12 practice weeks this fires exactly on the
    # three no-breakout weeks and on no breakout week (the one breakout week
    # with negative drift, a normal week, has median slope 0.033, well above
    # the 0.02 line). No single game can break out in a dead week, so the
    # only scoring answer is the empty list.
    if plat_drift < 0.0 and med_slope < 0.02:
        return True, []
    # Relative level-vs-need medians, for the peer-relative features.
    covers = []
    for g in elig:
        d = [float(v) for v in g["daily_visits"]]
        last3 = sum(d[-3:]) / 3.0
        need = (TARGET - float(g["visits"])) / 30.0
        covers.append(math.log10(last3 / need + 0.01) if need > 0 else math.log10(last3 + 0.01))
    med_cover = _median_of(covers)
    scored = []
    for g in elig:
        feats = extract_features(g, plat, med_slope, med_cover)
        scored.append((predict_proba(feats, model), str(g["id"])))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return False, scored


def rank_snapshot(snapshot, model):
    dead, scored = score_snapshot(snapshot, model)
    if dead or not scored or scored[0][0] < model.get("top_min", 0.2):
        return []
    theta = model.get("theta", 0.15)
    rho = model.get("rho", 0.3)
    cutoff = max(theta, rho * scored[0][0])
    picks = [gid for p, gid in scored if p >= cutoff][:10]
    return picks


def process_file(in_path, out_path, model):
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = rank_snapshot(snapshot, model)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}))


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    model = load_model()
    for name in sorted(os.listdir(inp)):
        if not name.endswith(".in"):
            continue
        process_file(os.path.join(inp, name),
                     os.path.join(out, name[:-3] + ".out"), model)


if __name__ == "__main__":
    main()
