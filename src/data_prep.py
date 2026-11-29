"""Phase 1 — raw data audit, cleaning and monthly panel construction."""
import numpy as np
import pandas as pd

from src.config import (LOYALTY_RAW, FLIGHT_RAW, CALENDAR_RAW, LOYALTY_CLEAN, PANEL,
                        update_metrics, log)

SEASON = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
          6: "summer", 7: "summer", 8: "summer", 9: "fall", 10: "fall", 11: "fall"}


def clean_loyalty(L: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    audit = {}
    L = L.copy()
    L.columns = [c.strip().lower().replace(" ", "_") for c in L.columns]
    audit["members_raw"] = int(len(L))
    audit["members_unique"] = int(L["loyalty_number"].nunique())

    sal_null = L["salary"].isna()
    audit["salary_null_rows"] = int(sal_null.sum())
    audit["salary_null_pct_college"] = float((L.loc[sal_null, "education"] == "College").mean())
    audit["college_rows"] = int((L["education"] == "College").sum())

    neg = L["salary"] < 0
    audit["negative_salary_rows"] = int(neg.sum())
    # Negative salaries are data-entry anomalies; we do not guess the sign -> NaN + flag.
    L["salary_negative_flag"] = neg.astype(int)
    L.loc[neg, "salary"] = np.nan
    L["salary_missing"] = L["salary"].isna().astype(int)

    L["enrollment_ym"] = (L["enrollment_year"] * 100 + L["enrollment_month"]).astype(int)
    L["cancellation_ym"] = L["cancellation_year"] * 100 + L["cancellation_month"]  # NaN if active
    audit["cancelled_members"] = int(L["cancellation_ym"].notna().sum())
    L["is_promo_2018"] = (L["enrollment_type"] == "2018 Promotion").astype(int)
    audit["promo_2018_members"] = int(L["is_promo_2018"].sum())
    audit["standard_members"] = int((L["is_promo_2018"] == 0).sum())
    promo = L[L.is_promo_2018 == 1]
    audit["promo_enrollment_range"] = [int(promo.enrollment_ym.min()), int(promo.enrollment_ym.max())]
    return L, audit


def build_panel(F: pd.DataFrame, L: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    audit = {}
    F = F.copy()
    F.columns = [c.strip().lower().replace(" ", "_") for c in F.columns]
    F = F.rename(columns={"total_flights": "flights", "points_accumulated": "points_acc",
                          "points_redeemed": "points_red", "dollar_cost_points_redeemed": "dollar_red"})
    key = ["loyalty_number", "year", "month"]
    audit["flight_rows_raw"] = int(len(F))
    dup_mask = F.duplicated(key, keep=False)
    audit["rows_in_duplicate_keys"] = int(dup_mask.sum())
    audit["duplicate_keys"] = int(F.loc[dup_mask, key].drop_duplicates().shape[0])
    audit["surplus_duplicate_rows"] = int(F.duplicated(key).sum())
    audit["exact_duplicate_rows"] = int(F.duplicated().sum())
    dd = F[dup_mask]
    nz = dd.groupby(key)["flights"].apply(lambda s: (s > 0).sum())
    audit["duplicate_keys_with_2plus_nonzero_flight_rows"] = int((nz >= 2).sum())
    # what drop_duplicates would have thrown away
    audit["flights_lost_if_drop_duplicates"] = int(F["flights"].sum() - F.drop_duplicates(key)["flights"].sum())

    P = F.groupby(key, as_index=False).sum()
    P["ym"] = P["year"] * 100 + P["month"]
    P = P.merge(L[["loyalty_number", "enrollment_ym", "cancellation_ym"]], on="loyalty_number", how="left")
    P["pre_enrollment"] = P["ym"] < P["enrollment_ym"]
    P["post_cancellation"] = P["cancellation_ym"].notna() & (P["ym"] > P["cancellation_ym"])
    P["season"] = P["month"].map(SEASON)
    audit["flights_pre_enrollment"] = int(P.loc[P.pre_enrollment, "flights"].sum())
    audit["flights_post_cancellation"] = int(P.loc[P.post_cancellation, "flights"].sum())
    P = P.drop(columns=["enrollment_ym", "cancellation_ym"])
    P = P[["loyalty_number", "year", "month", "ym", "flights", "distance", "points_acc", "points_red",
           "dollar_red", "pre_enrollment", "post_cancellation", "season"]]
    P = P.sort_values(["loyalty_number", "ym"]).reset_index(drop=True)
    audit["panel_rows"] = int(len(P))
    audit["panel_cols"] = int(P.shape[1])
    audit["panel_members"] = int(P["loyalty_number"].nunique())
    audit["panel_ym_range"] = [int(P.ym.min()), int(P.ym.max())]
    audit["panel_nulls"] = int(P.isna().sum().sum())
    return P, audit


def main():
    log("Phase 1: data prep started")
    L_raw = pd.read_csv(LOYALTY_RAW, encoding="utf-8-sig")
    F_raw = pd.read_csv(FLIGHT_RAW, encoding="utf-8-sig")
    cal = pd.read_csv(CALENDAR_RAW)
    L, a1 = clean_loyalty(L_raw)
    P, a2 = build_panel(F_raw, L)
    a = {**a1, **a2, "calendar_rows": int(len(cal)),
         "calendar_range": [cal["Date"].min(), cal["Date"].max()]}

    # promo cohort months of panel data after enrollment
    pm = P.merge(L[["loyalty_number", "is_promo_2018", "enrollment_ym"]], on="loyalty_number")
    promo_months = pm[(pm.is_promo_2018 == 1) & (pm.ym >= pm.enrollment_ym)].groupby("loyalty_number").size()
    a["promo_months_after_enrollment_median"] = float(promo_months.median())
    pts = pm[pm.distance > 0].assign(r=lambda d: d.points_acc / d.distance)
    a["points_per_distance_promo_median"] = float(pts[pts.is_promo_2018 == 1].r.median())
    a["points_per_distance_standard_median"] = float(pts[pts.is_promo_2018 == 0].r.median())

    L.to_csv(LOYALTY_CLEAN, index=False)
    P.to_csv(PANEL, index=False)
    update_metrics("data_audit", a)
    for k, v in a.items():
        log(f"  audit {k}: {v}")
    log(f"Phase 1 done: panel {P.shape}, loyalty {L.shape}")


if __name__ == "__main__":
    main()
