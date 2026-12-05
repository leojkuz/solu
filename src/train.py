"""Pipeline de validación limpia (GroupKFold por cliente + OOT sin fuga Jul->Ago)."""

from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from src.config import (
    ANOMALY_MONTH,
    CLEAN_MONTHS,
    DATE_COL,
    SEED,
    TARGET_COL,
    VAL_MONTH_EARLY,
    VAL_MONTH_MAIN,
    gini_score,
)
from src.features import add_client_id, build_baseline_matrices

DEFAULT_LGB_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "n_estimators": 2000,
    "random_state": SEED,
    "n_jobs": -1,
    "verbose": -1,
}

REG_TIGHT_PARAMS: dict[str, Any] = {
    **DEFAULT_LGB_PARAMS,
    "learning_rate": 0.03,
    "max_depth": 6,
    "num_leaves": 23,
    "min_child_samples": 120,
    "colsample_bytree": 0.65,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "n_estimators": 2500,
}


def split_oot(
    df: pl.DataFrame,
    val_month: str = VAL_MONTH_MAIN,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Separa estrictamente todos los cortes anteriores a val_month como train."""
    df_tr = df.filter(pl.col(DATE_COL) < val_month)
    df_va = df.filter(pl.col(DATE_COL) == val_month)
    return df_tr, df_va


def _fit_single_lgb(
    df_tr: pl.DataFrame,
    df_va: pl.DataFrame,
    params: dict[str, Any] | None = None,
    early_stopping_rounds: int = 100,
    extra_drop: Sequence[str] = (),
    sample_weight: np.ndarray | None = None,
) -> dict[str, Any]:
    """Entrena un LightGBM sobre (df_tr, df_va) devolviendo Gini, AUC, importancias y OOF."""
    cfg = {**DEFAULT_LGB_PARAMS, **(params or {})}
    X_tr, y_tr, X_va, y_va, cat_cols = build_baseline_matrices(
        df_tr, df_va, extra_drop=extra_drop
    )

    model = lgb.LGBMClassifier(**cfg)
    model.fit(
        X_tr,
        y_tr,
        sample_weight=sample_weight,
        eval_X=X_va,
        eval_y=y_va,
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
    )

    val_pred = model.predict_proba(X_va)[:, 1]
    tr_pred = model.predict_proba(X_tr)[:, 1]

    val_auc = float(roc_auc_score(y_va, val_pred))
    val_gini = gini_score(y_va.to_numpy(), val_pred)
    tr_gini = gini_score(y_tr.to_numpy(), tr_pred)

    imp = pd.DataFrame(
        {
            "feature": X_tr.columns,
            "gain": model.booster_.feature_importance(importance_type="gain"),
            "split": model.booster_.feature_importance(importance_type="split"),
        }
    ).sort_values("gain", ascending=False, ignore_index=True)
    imp["gain_pct"] = imp["gain"] / imp["gain"].sum()

    return {
        "n_train": len(X_tr),
        "n_val": len(X_va),
        "n_features": X_tr.shape[1],
        "best_iteration": int(model.best_iteration_),
        "train_gini": tr_gini,
        "val_auc": val_auc,
        "val_gini": val_gini,
        "val_pred": val_pred,
        "y_val": y_va.to_numpy(),
        "importance": imp,
        "model": model,
    }


def fit_eval_oot_lgb(
    df: pl.DataFrame,
    val_month: str = VAL_MONTH_MAIN,
    params: dict[str, Any] | None = None,
    early_stopping_rounds: int = 100,
    extra_drop: Sequence[str] = (),
) -> dict[str, Any]:
    """Entrena LightGBM en split OOT (todos los cortes < val_month como train)."""
    df_tr, df_va = split_oot(df, val_month=val_month)
    res = _fit_single_lgb(
        df_tr,
        df_va,
        params=params,
        early_stopping_rounds=early_stopping_rounds,
        extra_drop=extra_drop,
    )
    res["val_month"] = val_month
    return res


def run_oot_suite(
    df: pl.DataFrame,
    params: dict[str, Any] | None = None,
    extra_drop: Sequence[str] = (),
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Evalúa cortes OOT clásicos (conservado por compatibilidad con notebooks previos)."""
    results: dict[str, dict[str, Any]] = {}
    rows = []

    for label, month in [("OOT Early (Jul)", VAL_MONTH_EARLY), ("OOT Main (Ago)", VAL_MONTH_MAIN)]:
        res = fit_eval_oot_lgb(df, val_month=month, params=params, extra_drop=extra_drop)
        results[month] = res
        rows.append(
            {
                "split": label,
                "val_month": month,
                "n_train": res["n_train"],
                "n_val": res["n_val"],
                "n_features": res["n_features"],
                "best_iter": res["best_iteration"],
                "train_gini": res["train_gini"],
                "val_auc": res["val_auc"],
                "val_gini": res["val_gini"],
            }
        )

    return pd.DataFrame(rows), results


def evaluate_group_kfold_clean(
    df: pl.DataFrame,
    n_splits: int = 5,
    include_july_in_train: bool = False,
    july_weight: float = 1.0,
    july_mode: str = "all",
    july_ambig_weight: float = 0.0,
    params: dict[str, Any] | None = None,
    early_stopping_rounds: int = 100,
    extra_drop: Sequence[str] = (),
) -> dict[str, Any]:
    """Validación GroupKFold por cliente (_cid) sobre los 3 cortes limpios (May, Jun, Ago).

    Garantiza cero solapamiento de clientes entre train y validación (elimina memorización
    de IDs) y jamás mezcla la anomalía Jul->Ago.

    Modos para filas de julio (solo cuando include_july_in_train=True, estrictamente sobre
    clientes que NO están en el fold de validación):
    - "all": incluye todas las filas de julio con peso `july_weight`.
    - "drop_t1_ago1": excluye de julio únicamente las filas con (TARGET_jul=1 y TARGET_ago=1)
      calculado estrictamente con el agosto del propio fold de train; el resto usa `july_weight`.
    - "downweight_t1_ago1": conserva todo julio, dando `july_weight` a filas limpias y
      `july_ambig_weight` al subconjunto ambiguo (TARGET_jul=1 y TARGET_ago=1).
    - "relabel_t1_ago1_zero": reetiqueta a 0 el subconjunto (TARGET_jul=1 y TARGET_ago=1)
      en el train de julio y aplica `july_weight`.
    """
    df_with_cid = add_client_id(df)
    clean_df = df_with_cid.filter(pl.col(DATE_COL).is_in(list(CLEAN_MONTHS)))
    jul_df = df_with_cid.filter(pl.col(DATE_COL) == ANOMALY_MONTH)

    groups = clean_df["_cid"].to_numpy()
    y_all = clean_df[TARGET_COL].to_numpy()
    fechas = clean_df[DATE_COL].to_numpy()

    gkf = GroupKFold(n_splits=n_splits)
    oof_pred = np.zeros(clean_df.height, dtype=np.float64)
    fold_ginis: list[float] = []
    train_ginis: list[float] = []
    best_iters: list[int] = []
    imp_frames: list[pd.DataFrame] = []

    for tr_idx, va_idx in gkf.split(np.zeros(len(y_all)), y_all, groups):
        tr_pl = clean_df[tr_idx]
        va_pl = clean_df[va_idx]
        sw = None

        if include_july_in_train and july_mode != "none" and jul_df.height > 0:
            val_cids = va_pl.select("_cid").unique()
            jul_safe = jul_df.join(val_cids, on="_cid", how="anti")

            # Identificar clientes ambiguos (T_jul=1, T_ago=1) usando SOLO el agosto del fold de train
            if july_mode in ("drop_t1_ago1", "downweight_t1_ago1", "relabel_t1_ago1_zero"):
                ago_tr_pos = (
                    tr_pl.filter((pl.col(DATE_COL) == VAL_MONTH_MAIN) & (pl.col(TARGET_COL) == 1))
                    .select("_cid")
                    .unique()
                    .with_columns(pl.lit(True).alias("_ago_pos"))
                )
                jul_marked = jul_safe.join(ago_tr_pos, on="_cid", how="left").with_columns(
                    ((pl.col(TARGET_COL) == 1) & pl.col("_ago_pos").fill_null(False)).alias("_is_ambig")
                )

                if july_mode == "drop_t1_ago1":
                    jul_use = jul_marked.filter(~pl.col("_is_ambig")).drop(["_ago_pos", "_is_ambig"])
                    jul_w = np.full(jul_use.height, july_weight, dtype=np.float32)
                elif july_mode == "downweight_t1_ago1":
                    is_ambig_arr = jul_marked["_is_ambig"].to_numpy()
                    jul_use = jul_marked.drop(["_ago_pos", "_is_ambig"])
                    jul_w = np.where(is_ambig_arr, july_ambig_weight, july_weight).astype(np.float32)
                else:  # relabel_t1_ago1_zero
                    jul_use = jul_marked.with_columns(
                        pl.when(pl.col("_is_ambig"))
                        .then(pl.lit(0, dtype=jul_safe.schema[TARGET_COL]))
                        .otherwise(pl.col(TARGET_COL))
                        .alias(TARGET_COL)
                    ).drop(["_ago_pos", "_is_ambig"])
                    jul_w = np.full(jul_use.height, july_weight, dtype=np.float32)
            else:
                jul_use = jul_safe
                jul_w = np.full(jul_use.height, july_weight, dtype=np.float32)

            n_clean_tr = tr_pl.height
            tr_pl = pl.concat([tr_pl, jul_use])
            if not np.all(jul_w == 1.0):
                sw = np.concatenate([np.ones(n_clean_tr, dtype=np.float32), jul_w])

        res = _fit_single_lgb(
            tr_pl,
            va_pl,
            params=params,
            early_stopping_rounds=early_stopping_rounds,
            extra_drop=extra_drop,
            sample_weight=sw,
        )
        oof_pred[va_idx] = res["val_pred"]
        fold_ginis.append(res["val_gini"])
        train_ginis.append(res["train_gini"])
        best_iters.append(res["best_iteration"])
        imp_frames.append(res["importance"][["feature", "gain", "split"]])

    oof_gini = gini_score(y_all, oof_pred)
    oof_auc = float(roc_auc_score(y_all, oof_pred))
    by_month = {
        m: gini_score(y_all[fechas == m], oof_pred[fechas == m]) for m in CLEAN_MONTHS
    }

    mean_imp = (
        pd.concat(imp_frames, ignore_index=True)
        .groupby("feature", as_index=False)[["gain", "split"]]
        .mean()
        .sort_values("gain", ascending=False, ignore_index=True)
    )
    mean_imp["gain_pct"] = mean_imp["gain"] / mean_imp["gain"].sum()

    mean_train_gini = float(np.mean(train_ginis))
    fold_mean = float(np.mean(fold_ginis))

    return {
        "oof_gini": oof_gini,
        "oof_auc": oof_auc,
        "fold_mean": fold_mean,
        "fold_std": float(np.std(fold_ginis)),
        "mean_train_gini": mean_train_gini,
        "overfit_gap": mean_train_gini - fold_mean,
        "by_month": by_month,
        "mean_best_iter": float(np.mean(best_iters)),
        "n_features": res["n_features"],
        "oof_pred": oof_pred,
        "y_true": y_all,
        "importance": mean_imp,
    }


def evaluate_clean_oot(
    df: pl.DataFrame,
    params: dict[str, Any] | None = None,
    early_stopping_rounds: int = 100,
    extra_drop: Sequence[str] = (),
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Evalúa los 3 cortes Out-of-Time limpios (jamás cruza Jul en train -> Ago en val)."""
    specs = [
        ("OOT-1: May -> Jun", ["2025-05-31"], "2025-06-30"),
        ("OOT-2: May+Jun -> Ago (sin Jul)", ["2025-05-31", "2025-06-30"], "2025-08-31"),
        ("OOT-3: May+Jun -> Jul (ref.)", ["2025-05-31", "2025-06-30"], "2025-07-31"),
    ]
    rows = []
    results: dict[str, dict[str, Any]] = {}
    for label, tr_months, va_month in specs:
        df_tr = df.filter(pl.col(DATE_COL).is_in(tr_months))
        df_va = df.filter(pl.col(DATE_COL) == va_month)
        res = _fit_single_lgb(
            df_tr,
            df_va,
            params=params,
            early_stopping_rounds=early_stopping_rounds,
            extra_drop=extra_drop,
        )
        results[label] = res
        rows.append(
            {
                "split": label,
                "n_train": res["n_train"],
                "n_val": res["n_val"],
                "best_iter": res["best_iteration"],
                "train_gini": res["train_gini"],
                "val_gini": res["val_gini"],
            }
        )
    return pd.DataFrame(rows), results


def build_plan3c_folds(
    train_df: pl.DataFrame,
    test_df: pl.DataFrame | None = None,
    n_splits: int = 5,
    july_weight: float = 1.0,
    july_ambig_weight: float = 0.10,
    extra_drop: Sequence[str] = (),
) -> dict[str, Any]:
    """Precomputa los 5 folds oficiales de Plan 3c (GroupKFold por _cid + Julio quirúrgico).

    Centraliza la construcción de splits para que LightGBM, XGBoost, CatBoost, LR y MLP
    evalúen exactamente sobre las mismas filas, pesos y CategoricalDtype sin fuga.
    """
    df_cid = add_client_id(train_df)
    clean_df = df_cid.filter(pl.col(DATE_COL).is_in(list(CLEAN_MONTHS)))
    jul_df = df_cid.filter(pl.col(DATE_COL) == ANOMALY_MONTH)

    groups = clean_df["_cid"].to_numpy()
    y_all = clean_df[TARGET_COL].to_numpy()
    fechas = clean_df[DATE_COL].to_numpy()

    gkf = GroupKFold(n_splits=n_splits)
    folds: list[tuple[np.ndarray, pd.DataFrame, pd.Series, np.ndarray, pd.DataFrame, pd.Series, list[str]]] = []

    for tr_idx, va_idx in gkf.split(np.zeros(len(y_all)), y_all, groups):
        tr_pl = clean_df[tr_idx]
        va_pl = clean_df[va_idx]

        val_cids = va_pl.select("_cid").unique()
        jul_safe = jul_df.join(val_cids, on="_cid", how="anti")

        ago_tr_pos = (
            tr_pl.filter((pl.col(DATE_COL) == VAL_MONTH_MAIN) & (pl.col(TARGET_COL) == 1))
            .select("_cid")
            .unique()
            .with_columns(pl.lit(True).alias("_ago_pos"))
        )
        jul_marked = jul_safe.join(ago_tr_pos, on="_cid", how="left").with_columns(
            ((pl.col(TARGET_COL) == 1) & pl.col("_ago_pos").fill_null(False)).alias("_is_ambig")
        )
        is_ambig_arr = jul_marked["_is_ambig"].to_numpy()
        jul_use = jul_marked.drop(["_ago_pos", "_is_ambig"])
        jul_w = np.where(is_ambig_arr, july_ambig_weight, july_weight).astype(np.float32)

        n_clean_tr = tr_pl.height
        tr_plus = pl.concat([tr_pl, jul_use])
        sw = np.concatenate([np.ones(n_clean_tr, dtype=np.float32), jul_w])

        X_tr, y_tr, X_va, y_va, cats = build_baseline_matrices(tr_plus, va_pl, extra_drop=extra_drop)
        folds.append((va_idx, X_tr, y_tr, sw, X_va, y_va, cats))

    feature_cols = list(folds[0][1].columns)
    cat_cols = list(folds[0][6])

    test_pd_raw = None
    fold_X_tests: list[pd.DataFrame] = []
    if test_df is not None:
        test_pd_raw = test_df.select(feature_cols).to_pandas()
        for _, X_tr, _, _, _, _, cats in folds:
            X_te_f = test_pd_raw.copy()
            for c in cats:
                X_te_f[c] = X_te_f[c].astype(X_tr[c].dtype)
            fold_X_tests.append(X_te_f)

    return {
        "folds": folds,
        "fold_X_tests": fold_X_tests,
        "test_pd_raw": test_pd_raw,
        "y_all": y_all,
        "fechas": fechas,
        "groups": groups,
        "feature_cols": feature_cols,
        "cat_cols": cat_cols,
    }

