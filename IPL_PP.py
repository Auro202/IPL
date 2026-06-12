from io import StringIO
import pandas as pd
import numpy as np

# 4-feature OLS coefficients (refit on 413 matches, 2020-2025, without exp(-w))
# Features: runs_excl_extras, dots, boundaries, extras, intercept
COEFFICIENTS = np.array([1.8214, 1.0428, -1.8753, 1.2956, 7.4721])


def predict(match_data, ball_by_ball_data):
    df = pd.read_csv(StringIO(ball_by_ball_data))
    df["runs_off_bat"] = pd.to_numeric(df["runs_off_bat"], errors="coerce").fillna(0)
    df["extras"] = pd.to_numeric(df["extras"], errors="coerce").fillna(0)
    if "wicket_type" not in df.columns:
        df["wicket_type"] = np.nan
    if "innings" in df.columns:
        df = df[df["innings"] == 1]
    df = df[df["ball"] < 3.0]

    # --- Base features ---
    runs_excl_extras = int(df["runs_off_bat"].sum())
    extras = int(df["extras"].sum())
    df["total_run"] = df["runs_off_bat"] + df["extras"]
    df["is_wicket"] = df["wicket_type"].notna()
    dots = int(((df["total_run"] == 0) & (~df["is_wicket"])).sum())
    fours = int((df["runs_off_bat"] == 4).sum())
    sixes = int((df["runs_off_bat"] == 6).sum())
    boundaries = fours + sixes
    wickets = int(df["wicket_type"].notna().sum())

    # --- 4-feature OLS prediction ---
    features = np.array([runs_excl_extras, dots, boundaries, extras, 1.0])
    ols = float(np.dot(COEFFICIENTS, features))

    # --- Post-hoc wicket penalty ---
    # 0 or 1 wicket: no penalty; 2+ wickets: subtract (w-1)*4
    penalty = max(0, (wickets - 1) * 4)
    base = ols - penalty

    # --- Over-by-over runs ---
    df["over_num"] = df["ball"].apply(lambda b: int(b))
    over1 = int(df.loc[df["over_num"] == 0, "total_run"].sum())
    over2 = int(df.loc[df["over_num"] == 1, "total_run"].sum())
    over3 = int(df.loc[df["over_num"] == 2, "total_run"].sum())

    # --- First wicket ball position (legal deliveries, excluding wides) ---
    has_wides_col = "wides" in df.columns
    first_wkt_ball = None
    legal = 0
    for _, row in df.sort_values("ball").iterrows():
        if has_wides_col:
            w = pd.to_numeric(row.get("wides", 0), errors="coerce")
            if not np.isnan(w) and w > 0:
                continue
        legal += 1
        if row["is_wicket"] and first_wkt_ball is None:
            first_wkt_ball = legal
            break

    # --- INC/DEC rule-tree ---
    return _apply_rules(base, over1, over2, over3, wickets, first_wkt_ball)


def _apply_rules(base, o1, o2, o3, wkts, first_wkt):
    """Momentum-based rule-tree (INC/DEC only) layered on top of OLS + penalty."""
    spread = max(o1, o2, o3) - min(o1, o2, o3)
    if spread < 4:
        return base

    # Strictly increasing: o1 < o2 < o3
    if o1 < o2 and o2 < o3:
        return _inc(base, wkts, first_wkt)

    # Strictly decreasing: o1 > o2 > o3
    if o1 > o2 and o2 > o3:
        return _dec(base, wkts, first_wkt)

    # All other patterns: no adjustment
    return base


def _inc(base, wkts, first_wkt):
    if wkts >= 3:
        return base - 2
    if wkts == 0:
        return base + 6
    if wkts == 1:
        if first_wkt and first_wkt <= 9:
            return base + 6
        elif first_wkt and first_wkt <= 14:
            return base + 4
        else:
            return base
    if wkts == 2:
        return base
    return base


def _dec(base, wkts, first_wkt):
    if wkts == 0:
        return base - 6
    if wkts == 1:
        if first_wkt and first_wkt <= 9:
            return base - 6
        elif first_wkt and first_wkt <= 14:
            return base - 4
        else:
            return base
    if wkts >= 2:
        return base - 6
    return base


