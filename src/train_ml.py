"""Phase 3 — model benchmarking, tuning, calibration, leakage experiments, explainability.

Validation protocol
-------------------
* Out-of-time test: t0 = 201807 (scored on Jul-Dec 2018 outcomes). Never used for selection.
* Training: t0 in TRAIN_CUTOFFS (201707, 201710, 201801). Every training label window ends by
  201806, so the whole training set is genuinely observable on 1 July 2018.
* Model selection & tuning: 5-fold StratifiedGroupKFold grouped by loyalty_number on the
  training rows (a member never appears in both a fit fold and its validation fold).
"""
import itertools
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (GradientBoostingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (MODEL_TABLE, PANEL, MODEL_PATH, FEATURE_LIST, TEST_SCORES, RANDOM_STATE,
                        TRAIN_CUTOFFS, OVERLAP_CUTOFFS, TEST_CUTOFF, update_metrics, log)
from src.features import FEATURES

RS = RANDOM_STATE


def lift_at(y, p, k):
    y = np.asarray(y)
    order = np.argsort(-np.asarray(p), kind="stable")[:k]
    return float(y[order].mean() / y.mean())


def ece(y, p, bins=10):
    """Expected calibration error with equal-frequency bins (rare-event friendly)."""
    df = pd.DataFrame({"y": y, "p": p})
    df["b"] = pd.qcut(df["p"].rank(method="first"), bins, labels=False)
    g = df.groupby("b").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((g["n"] * (g["y"] - g["p"]).abs()).sum() / len(df))


def scores(y, p):
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)), "mean_pred": float(np.mean(p)),
            "base_rate": float(np.mean(y)), "lift_top100": lift_at(y, p, 100),
            "lift_top300": lift_at(y, p, 300), "lift_top500": lift_at(y, p, 500)}


def make_lr(C):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(C=C, max_iter=5000, random_state=RS))


def make_rf(leaf):
    return make_pipeline(SimpleImputer(strategy="constant", fill_value=-1),
                         RandomForestClassifier(n_estimators=300, min_samples_leaf=leaf, max_features="sqrt",
                                                n_jobs=-1, random_state=RS))


def make_gbc(depth):
    return make_pipeline(SimpleImputer(strategy="constant", fill_value=-1),
                         GradientBoostingClassifier(n_estimators=300, max_depth=depth, learning_rate=0.03,
                                                    subsample=0.8, min_samples_leaf=50, random_state=RS))


def make_hgb(max_depth, learning_rate, min_samples_leaf, l2_regularization, max_iter):
    return HistGradientBoostingClassifier(max_depth=max_depth, learning_rate=learning_rate,
                                          min_samples_leaf=min_samples_leaf, l2_regularization=l2_regularization,
                                          max_iter=max_iter, early_stopping=False, random_state=RS)


def oof_predict(model, X, y, folds):
    oof = np.zeros(len(y))
    for a, b in folds:
        m = clone(model).fit(X.iloc[a], y[a])
        oof[b] = m.predict_proba(X.iloc[b])[:, 1]
    return oof


def candidate_grid():
    cands = {}
    for C in [0.01, 0.1, 1.0]:
        cands[f"logreg_C{C}"] = ("Logistic Regression", make_lr(C), {"C": C})
    for leaf in [20, 50]:
        cands[f"rf_leaf{leaf}"] = ("Random Forest", make_rf(leaf), {"min_samples_leaf": leaf})
    for d in [3]:
        cands[f"gbc_d{d}"] = ("GradientBoostingClassifier", make_gbc(d), {"max_depth": d})
    for d, lr, leaf, l2 in itertools.product([3, 4], [0.02, 0.05], [50, 100, 200], [1.0, 5.0]):
        p = dict(max_depth=d, learning_rate=lr, min_samples_leaf=leaf, l2_regularization=l2, max_iter=300)
        cands[f"hgb_d{d}_lr{lr}_leaf{leaf}_l2{l2}"] = ("HistGradientBoosting", make_hgb(**p), p)
    return cands


def leak_columns(MT: pd.DataFrame, P: pd.DataFrame) -> pd.DataFrame:
    """Deliberately contaminated features (post-cutoff information)."""
    f0 = P[["loyalty_number", "ym", "flights"]].rename(columns={"ym": "t0", "flights": "LEAK_flights_in_t0_month"})
    out = MT.merge(f0, on=["loyalty_number", "t0"], how="left")
    out["LEAK_flights_in_t0_month"] = out["LEAK_flights_in_t0_month"].fillna(0)
    out["LEAK_future_6m_flights"] = out["future_flights_6m"]
    return out


def main():
    log("Phase 3: model training started")
    MT = pd.read_csv(MODEL_TABLE)
    P = pd.read_csv(PANEL, usecols=["loyalty_number", "ym", "flights"])
    tr = MT[MT.t0.isin(TRAIN_CUTOFFS)].reset_index(drop=True)
    te = MT[MT.t0 == TEST_CUTOFF].reset_index(drop=True)
    assert te.label_d4.sum() == 319 and len(te) == 12170
    Xtr, ytr, gtr = tr[FEATURES], tr.label_d4.to_numpy(), tr.loyalty_number.to_numpy()
    Xte, yte = te[FEATURES], te.label_d4.to_numpy()
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=RS).split(Xtr, ytr, gtr))
    log(f"  train rows={len(tr)} (cutoffs {TRAIN_CUTOFFS}, pos={ytr.sum()}), test rows={len(te)} pos={yte.sum()}")

    # ---------- 1. benchmark + tune on grouped CV ----------
    rows = []
    for key, (family, model, params) in candidate_grid().items():
        oof = oof_predict(model, Xtr, ytr, folds)
        rows.append({"key": key, "family": family, "params": params, "cv_roc_auc": float(roc_auc_score(ytr, oof)),
                     "cv_pr_auc": float(average_precision_score(ytr, oof))})
    cv = pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False)
    best_per_family = cv.groupby("family", sort=False).head(1).reset_index(drop=True)
    log("  best CV config per family:\n" + best_per_family[["family", "key", "cv_roc_auc"]].to_string())
    gb_families = ["HistGradientBoosting", "GradientBoostingClassifier"]
    champ_row = cv[cv.family.isin(gb_families)].iloc[0]
    grid = candidate_grid()

    benchmark = []
    test_preds = {}
    for _, r in best_per_family.iterrows():
        m = clone(grid[r.key][1]).fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        test_preds[r.family] = p
        benchmark.append({"model": r.family, "config": r.key, "params": r.params,
                          "cv_roc_auc": r.cv_roc_auc, **{f"test_{k}": v for k, v in scores(yte, p).items()}})

    # ---------- 2. calibration (decided on training CV only) ----------
    base = grid[champ_row.key][1]
    oof_raw = oof_predict(base, Xtr, ytr, folds)
    calib = {"raw": {"cv_brier": float(brier_score_loss(ytr, oof_raw)), "cv_roc_auc": float(roc_auc_score(ytr, oof_raw)),
                     "cv_ece": ece(ytr, oof_raw)}}
    for method in ["sigmoid", "isotonic"]:
        cc = CalibratedClassifierCV(clone(base), method=method, cv=3)
        oof = oof_predict(cc, Xtr, ytr, folds)
        calib[method] = {"cv_brier": float(brier_score_loss(ytr, oof)), "cv_roc_auc": float(roc_auc_score(ytr, oof)),
                         "cv_ece": ece(ytr, oof)}
    best_method = "raw"
    for method in ["sigmoid", "isotonic"]:
        c = calib[method]
        if (c["cv_brier"] < calib[best_method]["cv_brier"]
                and c["cv_roc_auc"] >= calib["raw"]["cv_roc_auc"] - 0.005):
            best_method = method
    log(f"  calibration CV: {json.dumps(calib)} -> chosen: {best_method}")

    raw_model = clone(base).fit(Xtr, ytr)
    p_raw = raw_model.predict_proba(Xte)[:, 1]
    if best_method == "raw":
        final = raw_model
    else:
        final = CalibratedClassifierCV(clone(base), method=best_method, cv=StratifiedGroupKFold(3, shuffle=True, random_state=RS))
        final.fit(Xtr, ytr, groups=gtr) if _supports_groups() else final.fit(Xtr, ytr)
    p_final = final.predict_proba(Xte)[:, 1]
    for method in ["raw", "sigmoid", "isotonic"]:
        if method == "raw":
            pt = p_raw
        else:
            pt = CalibratedClassifierCV(clone(base), method=method, cv=3).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        calib[method].update({f"test_{k}": v for k, v in scores(yte, pt).items()})
        calib[method]["test_ece"] = ece(yte, pt)

    champion = {"model": "Tuned Gradient Boosting (" + champ_row.family + ")", "config": champ_row.key,
                "params": champ_row.params, "calibration": best_method, "cv_roc_auc": float(champ_row.cv_roc_auc),
                **{f"test_{k}": v for k, v in scores(yte, p_final).items()}, "test_ece": ece(yte, p_final)}
    log(f"  champion: {champion}")

    # ---------- 3. training-window overlap setup (spec comparison, not deployable) ----------
    tr_ov = MT[MT.t0.isin(OVERLAP_CUTOFFS)]
    m_ov = clone(base).fit(tr_ov[FEATURES], tr_ov.label_d4)
    p_ov = m_ov.predict_proba(Xte)[:, 1]
    m_01 = clone(base).fit(MT.loc[MT.t0 == 201801, FEATURES], MT.loc[MT.t0 == 201801, "label_d4"])
    p_01 = m_01.predict_proba(Xte)[:, 1]
    overlap_members = len(set(tr_ov.loc[tr_ov.t0 == 201804, "loyalty_number"]) & set(te.loyalty_number))
    setups = {
        "deployable_201707_201710_201801": {"train_cutoffs": TRAIN_CUTOFFS, "label_windows_end": 201806,
                                            "deployable_at_201807": True, **scores(yte, p_raw)},
        "single_201801": {"train_cutoffs": [201801], "label_windows_end": 201806, "deployable_at_201807": True,
                          **scores(yte, p_01)},
        "overlap_201801_201804": {"train_cutoffs": OVERLAP_CUTOFFS, "label_windows_end": 201809,
                                  "deployable_at_201807": False, "overlap_months_with_test_outcomes": 3,
                                  "members_shared_with_test": overlap_members, **scores(yte, p_ov)},
    }
    log(f"  training-setup comparison: { {k: round(v['roc_auc'], 4) for k, v in setups.items()} }")

    # ---------- 4. deliberate leakage experiment ----------
    MTL = leak_columns(MT, P)
    trl, tel = MTL[MTL.t0.isin(TRAIN_CUTOFFS)], MTL[MTL.t0 == TEST_CUTOFF]
    leak = {"honest": {"features": "pre-cutoff only", **scores(yte, p_raw)}}
    for name, cols in {"leak_offbyone_t0_month": ["LEAK_flights_in_t0_month"],
                       "leak_future_6m_flights": ["LEAK_future_6m_flights"]}.items():
        mm = clone(base).fit(trl[FEATURES + cols], trl.label_d4)
        pl = mm.predict_proba(tel[FEATURES + cols])[:, 1]
        leak[name] = {"features": "+ " + ", ".join(cols), **scores(tel.label_d4, pl)}
    log(f"  leak experiment AUCs: { {k: round(v['roc_auc'], 4) for k, v in leak.items()} }")

    # ---------- 5. explainability ----------
    pi = permutation_importance(final, Xte, yte, scoring="roc_auc", n_repeats=10, random_state=RS, n_jobs=-1)
    imp = pd.DataFrame({"feature": FEATURES, "importance_mean": pi.importances_mean, "importance_std": pi.importances_std})
    imp["direction_spearman_with_p"] = [float(pd.Series(Xte[f]).corr(pd.Series(p_final), method="spearman"))
                                        if Xte[f].nunique() > 1 else 0.0 for f in FEATURES]
    imp = imp.sort_values("importance_mean", ascending=False).reset_index(drop=True)

    # ---------- persist ----------
    joblib.dump(final, MODEL_PATH)
    FEATURE_LIST.write_text(json.dumps(FEATURES, indent=2))
    out = te[["loyalty_number", "label_d4", "label_component", "future_flights_6m"] + FEATURES].copy()
    out["p_churn"] = p_final
    out["p_churn_raw"] = p_raw
    out.to_csv(TEST_SCORES, index=False)
    benchmark.append({k: v for k, v in champion.items()})
    for name in ["leak_offbyone_t0_month", "leak_future_6m_flights"]:
        benchmark.append({"model": f"LEAKED GB ({name})", "config": champ_row.key,
                          **{f"test_{k}": v for k, v in leak[name].items() if k != "features"}})
    update_metrics("modeling", {
        "train_rows": int(len(tr)), "train_positives": int(ytr.sum()), "test_rows": int(len(te)),
        "test_positives": int(yte.sum()), "n_candidates_cv": int(len(cv)),
        "cv_leaderboard_top10": cv.head(10).to_dict("records"),
        "benchmark": benchmark, "champion": champion, "calibration": calib,
        "training_setups": setups, "leak_experiment": leak,
        "permutation_importance": imp.to_dict("records"),
    })
    log("Phase 3 done")


def _supports_groups():
    import inspect
    return "groups" in inspect.signature(CalibratedClassifierCV.fit).parameters


if __name__ == "__main__":
    main()
