"""Replicación modular end-to-end del pipeline oficial v2 (95 features, Plan 3c, 7 modelos + ensamble).

Ejecución típica desde la raíz del proyecto:
    python -m src.replicate_v2 --stage base
    python -m src.replicate_v2 --stage all
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from scipy.optimize import minimize, nnls
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

from src.config import (
    ID_COL,
    OOF_CACHE_DIR,
    SEED,
    SUBMISSIONS_DIR,
    gini_score,
    load_raw_data,
)
from src.features import build_feature_dataset
from src.train import REG_TIGHT_PARAMS, build_plan3c_folds, evaluate_group_kfold_clean

LGB_PROFILES: dict[str, dict[str, Any]] = {
    "lgbm1_gbdt": {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.02,
        "n_estimators": 4000,
        "extra_trees": False,
        "max_depth": 6,
        "num_leaves": 18,
        "min_child_samples": 350,
        "colsample_bytree": 0.50,
        "subsample": 0.80,
        "subsample_freq": 1,
        "reg_alpha": 0.5,
        "reg_lambda": 12.0,
        "min_split_gain": 0.20,
        "cat_smooth": 20.0,
        "max_bin": 255,
        "random_state": SEED,
        "n_jobs": -1,
        "verbose": -1,
    },
    "lgbm2_et": {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.02,
        "n_estimators": 4000,
        "extra_trees": True,
        "max_depth": 6,
        "num_leaves": 31,
        "min_child_samples": 120,
        "colsample_bytree": 0.55,
        "subsample": 0.80,
        "subsample_freq": 1,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "min_split_gain": 0.0,
        "cat_smooth": 20.0,
        "max_bin": 255,
        "random_state": SEED,
        "n_jobs": -1,
        "verbose": -1,
    },
    "lgbm3_et_reg": {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.02,
        "n_estimators": 4000,
        "extra_trees": True,
        "max_depth": 5,
        "num_leaves": 23,
        "min_child_samples": 140,
        "colsample_bytree": 0.45,
        "subsample": 0.88,
        "subsample_freq": 1,
        "reg_alpha": 10.0,
        "reg_lambda": 7.5,
        "min_split_gain": 0.02,
        "cat_smooth": 20.0,
        "max_bin": 255,
        "random_state": SEED,
        "n_jobs": -1,
        "verbose": -1,
    },
}


def get_xgb_profiles(device: str = "cuda") -> dict[str, dict[str, Any]]:
    return {
        "xgb1": {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "tree_method": "hist",
            "device": device,
            "enable_categorical": True,
            "max_cat_to_onehot": 8,
            "learning_rate": 0.02,
            "n_estimators": 4000,
            "early_stopping_rounds": 120,
            "max_depth": 6,
            "min_child_weight": 100.0,
            "gamma": 0.20,
            "colsample_bytree": 0.50,
            "colsample_bylevel": 0.80,
            "subsample": 0.80,
            "reg_alpha": 1.0,
            "reg_lambda": 15.0,
            "max_bin": 256,
            "random_state": SEED,
            "n_jobs": -1,
        },
        "xgb2": {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "tree_method": "hist",
            "device": device,
            "enable_categorical": True,
            "max_cat_to_onehot": 8,
            "learning_rate": 0.02,
            "n_estimators": 4000,
            "early_stopping_rounds": 120,
            "max_depth": 5,
            "min_child_weight": 160.0,
            "gamma": 0.10,
            "colsample_bytree": 0.42,
            "colsample_bylevel": 0.80,
            "subsample": 0.85,
            "reg_alpha": 5.0,
            "reg_lambda": 25.0,
            "max_bin": 256,
            "random_state": SEED + 7,
            "n_jobs": -1,
        },
    }


def _monthly_summary(y_true: np.ndarray, fechas: np.ndarray, pred: np.ndarray) -> tuple[float, float, float, float, float]:
    og = gini_score(y_true, pred)
    auc = 0.5 * (1.0 + og)
    g_may = gini_score(y_true[fechas == "2025-05-31"], pred[fechas == "2025-05-31"])
    g_jun = gini_score(y_true[fechas == "2025-06-30"], pred[fechas == "2025-06-30"])
    g_ago = gini_score(y_true[fechas == "2025-08-31"], pred[fechas == "2025-08-31"])
    return og, auc, g_may, g_jun, g_ago


def run_stage_base(tr_v2: pl.DataFrame) -> None:
    print("=== STAGE BASE: Verificación de paridad v2 (95 cols, Plan 3c, REG_TIGHT_PARAMS) ===", flush=True)
    t0 = time.perf_counter()
    res = evaluate_group_kfold_clean(
        tr_v2,
        include_july_in_train=True,
        july_mode="downweight_t1_ago1",
        july_weight=1.0,
        july_ambig_weight=0.10,
        params=REG_TIGHT_PARAMS,
    )
    elapsed = time.perf_counter() - t0
    print(
        f"Base v2 ({elapsed:.1f}s) | feats={res['n_features']} | iter={res['mean_best_iter']:.0f} "
        f"| OOF Gini={res['oof_gini']:.6f} (ref: 0.4529) | OOF AUC={res['oof_auc']:.6f} (ref: 0.72645) "
        f"| gap={res['overfit_gap']:.4f} (ref: 0.0759) | std={res['fold_std']:.4f}",
        flush=True,
    )
    print(
        f"  May={res['by_month']['2025-05-31']:.4f} (0.4644) "
        f"| Jun={res['by_month']['2025-06-30']:.4f} (0.4427) "
        f"| Ago={res['by_month']['2025-08-31']:.4f} (0.4513)",
        flush=True,
    )


def run_stage_lgb(bundle: dict[str, Any], force: bool = False, model_name: str = "all") -> None:
    OOF_CACHE_DIR.mkdir(exist_ok=True)
    cache_path = OOF_CACHE_DIR / "lgb_v2_3profiles.npz"

    folds = bundle["folds"]
    fold_X_tests = bundle["fold_X_tests"]
    y_all = bundle["y_all"]
    fechas = bundle["fechas"]
    n_test = len(bundle["test_pd_raw"])

    payload: dict[str, Any] = {"y_true": y_all, "fechas": fechas}
    if cache_path.exists() and not force:
        with np.load(cache_path, allow_pickle=True) as existing:
            for k in existing.files:
                payload[k] = existing[k]

    target_keys = list(LGB_PROFILES.keys()) if model_name == "all" else [model_name]
    print(f"=== STAGE LGB (Paso 3B): {target_keys} (5 folds, lr=0.02, 95 cols) ===", flush=True)

    for key in target_keys:
        if not force and f"oof_{key}" in payload and f"test_{key}" in payload:
            og, auc, g_may, g_jun, g_ago = _monthly_summary(y_all, fechas, payload[f"oof_{key}"])
            print(
                f"SKIP {key:12s} (en caché) | OOF Gini={og:.6f} | AUC={auc:.6f} "
                f"| May={g_may:.4f} Jun={g_jun:.4f} Ago={g_ago:.4f}",
                flush=True,
            )
            continue

        params = LGB_PROFILES[key]
        t0 = time.perf_counter()
        oof = np.zeros(len(y_all), dtype=np.float64)
        te_folds = np.zeros((len(folds), n_test), dtype=np.float64)
        f_ginis, t_ginis, iters = [], [], []

        for f_idx, (va_idx, X_tr, y_tr, sw, X_va, y_va, cats) in enumerate(folds):
            model = lgb.LGBMClassifier(**params)
            model.fit(
                X_tr,
                y_tr,
                sample_weight=sw,
                eval_X=X_va,
                eval_y=y_va,
                categorical_feature=cats,
                callbacks=[lgb.early_stopping(120, verbose=False)],
            )
            vp = model.predict_proba(X_va)[:, 1]
            tp = model.predict_proba(X_tr)[:, 1]
            oof[va_idx] = vp
            te_folds[f_idx] = model.predict_proba(fold_X_tests[f_idx])[:, 1]
            f_ginis.append(gini_score(y_va.to_numpy(), vp))
            t_ginis.append(gini_score(y_tr.to_numpy(), tp))
            iters.append(int(model.best_iteration_))

        payload[f"oof_{key}"] = oof
        payload[f"test_{key}"] = te_folds.mean(axis=0)
        # Guardado incremental tras cada perfil para no perder cómputo si se interrumpe
        np.savez_compressed(cache_path, **payload)

        og, auc, g_may, g_jun, g_ago = _monthly_summary(y_all, fechas, oof)
        gap = float(np.mean(t_ginis) - np.mean(f_ginis))
        print(
            f"OK {key:13s} ({time.perf_counter()-t0:5.1f}s) | iter={np.mean(iters):4.0f} "
            f"| OOF Gini={og:.6f} | AUC={auc:.6f} | gap={gap:.4f} "
            f"| May={g_may:.4f} Jun={g_jun:.4f} Ago={g_ago:.4f}",
            flush=True,
        )

    print(f"Caché actualizado: {cache_path}", flush=True)


def run_stage_xgb(bundle: dict[str, Any], device: str = "cuda", force: bool = False) -> None:
    OOF_CACHE_DIR.mkdir(exist_ok=True)
    cache_path = OOF_CACHE_DIR / "xgb_v2.npz"
    if cache_path.exists() and not force:
        print(f"=== STAGE XGB: Ya existe caché en {cache_path.name} (usa --force para recalcular) ===", flush=True)
        return

    print(f"=== STAGE XGB (Paso 4A): 2 Perfiles XGBoost hist (device={device}, 5 folds, lr=0.02) ===", flush=True)
    folds = bundle["folds"]
    fold_X_tests = bundle["fold_X_tests"]
    y_all = bundle["y_all"]
    fechas = bundle["fechas"]
    n_test = len(bundle["test_pd_raw"])

    payload: dict[str, Any] = {}
    for key, params in get_xgb_profiles(device=device).items():
        t0 = time.perf_counter()
        oof = np.zeros(len(y_all), dtype=np.float64)
        te_folds = np.zeros((len(folds), n_test), dtype=np.float64)
        f_ginis, t_ginis, iters = [], [], []

        for f_idx, (va_idx, X_tr, y_tr, sw, X_va, y_va, _cats) in enumerate(folds):
            model = xgb.XGBClassifier(**params)
            model.fit(
                X_tr,
                y_tr,
                sample_weight=sw,
                eval_set=[(X_va, y_va)],
                verbose=False,
            )
            vp = model.predict_proba(X_va)[:, 1]
            tp = model.predict_proba(X_tr)[:, 1]
            oof[va_idx] = vp
            te_folds[f_idx] = model.predict_proba(fold_X_tests[f_idx])[:, 1]
            f_ginis.append(gini_score(y_va.to_numpy(), vp))
            t_ginis.append(gini_score(y_tr.to_numpy(), tp))
            iters.append(int(model.best_iteration))

        te_mean = te_folds.mean(axis=0)
        payload[f"oof_{key}"] = oof
        payload[f"test_{key}"] = te_mean

        og, auc, g_may, g_jun, g_ago = _monthly_summary(y_all, fechas, oof)
        gap = float(np.mean(t_ginis) - np.mean(f_ginis))
        print(
            f"OK {key:13s} ({time.perf_counter()-t0:5.1f}s) | iter={np.mean(iters):4.0f} "
            f"| OOF Gini={og:.6f} | AUC={auc:.6f} | gap={gap:.4f} "
            f"| May={g_may:.4f} Jun={g_jun:.4f} Ago={g_ago:.4f}",
            flush=True,
        )

    np.savez_compressed(cache_path, **payload)
    print(f"Guardado: {cache_path}", flush=True)


def run_stage_nonboost(bundle: dict[str, Any], force: bool = False) -> None:
    OOF_CACHE_DIR.mkdir(exist_ok=True)
    cache_path = OOF_CACHE_DIR / "nonboost_v2.npz"
    if cache_path.exists() and not force:
        print(f"=== STAGE NONBOOST: Ya existe caché en {cache_path.name} (usa --force para recalcular) ===", flush=True)
        return

    print("=== STAGE NONBOOST (Paso 4C): LR-Quantile + MLP-Tabular (5 folds, leak-free) ===", flush=True)
    t_all = time.perf_counter()
    folds = bundle["folds"]
    y_all = bundle["y_all"]
    fechas = bundle["fechas"]
    test_pd_raw = bundle["test_pd_raw"]
    cat_cols = bundle["cat_cols"]
    num_cols = [c for c in bundle["feature_cols"] if c not in cat_cols]

    oof_lr = np.zeros(len(y_all), dtype=np.float64)
    oof_mlp = np.zeros(len(y_all), dtype=np.float64)
    te_lr_folds = np.zeros((len(folds), len(test_pd_raw)), dtype=np.float64)
    te_mlp_folds = np.zeros((len(folds), len(test_pd_raw)), dtype=np.float64)

    def _prep_cat_obj(df_pd: pd.DataFrame) -> pd.DataFrame:
        out = df_pd.copy()
        for c in cat_cols:
            out[c] = out[c].astype("object").fillna("__NA__").astype(str)
        return out

    X_te_clean = _prep_cat_obj(test_pd_raw)

    for f_idx, (va_idx, X_tr, y_tr, sw, X_va, y_va, _cats) in enumerate(folds):
        tf = time.perf_counter()
        pre = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline(
                        [
                            ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                            (
                                "qt",
                                QuantileTransformer(
                                    n_quantiles=500,
                                    output_distribution="normal",
                                    subsample=100_000,
                                    random_state=SEED + f_idx,
                                ),
                            ),
                        ]
                    ),
                    num_cols,
                ),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    cat_cols,
                ),
            ],
            n_jobs=1,
        )

        X_tr_m = pre.fit_transform(_prep_cat_obj(X_tr)).astype(np.float32)
        X_va_m = pre.transform(_prep_cat_obj(X_va)).astype(np.float32)
        X_te_m = pre.transform(X_te_clean).astype(np.float32)
        y_tr_np = y_tr.to_numpy()
        y_va_np = y_va.to_numpy()

        lr = LogisticRegression(C=0.05, max_iter=200, random_state=SEED)
        lr.fit(X_tr_m, y_tr_np, sample_weight=sw)
        vp_lr = lr.predict_proba(X_va_m)[:, 1]
        oof_lr[va_idx] = vp_lr
        te_lr_folds[f_idx] = lr.predict_proba(X_te_m)[:, 1]

        keep_mask = sw >= 0.5
        mlp = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=0.10,
            batch_size=2048,
            learning_rate_init=1.5e-3,
            max_iter=20,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=4,
            random_state=SEED + f_idx,
        )
        mlp.fit(X_tr_m[keep_mask], y_tr_np[keep_mask])
        vp_mlp = mlp.predict_proba(X_va_m)[:, 1]
        oof_mlp[va_idx] = vp_mlp
        te_mlp_folds[f_idx] = mlp.predict_proba(X_te_m)[:, 1]

        print(
            f"  Fold {f_idx+1}/5 ({time.perf_counter()-tf:4.1f}s) "
            f"| LR={gini_score(y_va_np, vp_lr):.4f} | MLP={gini_score(y_va_np, vp_mlp):.4f} (ep={mlp.n_iter_})",
            flush=True,
        )

    test_lr = te_lr_folds.mean(axis=0)
    test_mlp = te_mlp_folds.mean(axis=0)
    np.savez_compressed(cache_path, oof_lr=oof_lr, oof_mlp=oof_mlp, test_lr=test_lr, test_mlp=test_mlp)

    for lbl, arr in [("lr_quantile", oof_lr), ("mlp_tabular", oof_mlp)]:
        og, auc, g_may, g_jun, g_ago = _monthly_summary(y_all, fechas, arr)
        print(
            f"OK {lbl:13s} | OOF Gini={og:.6f} | AUC={auc:.6f} "
            f"| May={g_may:.4f} Jun={g_jun:.4f} Ago={g_ago:.4f}",
            flush=True,
        )
    print(f"Guardado: {cache_path} ({time.perf_counter()-t_all:.1f}s)", flush=True)


def run_stage_ensemble(bundle: dict[str, Any], test_v2: pl.DataFrame, sample_sub: pl.DataFrame) -> None:
    print("=== STAGE ENSEMBLE (Paso 4D + Celda 40): Torneo de Combinaciones y 3 Envíos Auditados ===", flush=True)
    d_lgb = np.load(OOF_CACHE_DIR / "lgb_v2_3profiles.npz", allow_pickle=True)
    d_xgb = np.load(OOF_CACHE_DIR / "xgb_v2.npz", allow_pickle=True)
    d_nb = np.load(OOF_CACHE_DIR / "nonboost_v2.npz", allow_pickle=True)

    y_oof = d_lgb["y_true"]
    fechas_oof = d_lgb["fechas"]

    models = [
        ("lgbm1_gbdt", d_lgb["oof_lgbm1_gbdt"], d_lgb["test_lgbm1_gbdt"]),
        ("lgbm2_et", d_lgb["oof_lgbm2_et"], d_lgb["test_lgbm2_et"]),
        ("lgbm3_et_reg", d_lgb["oof_lgbm3_et_reg"], d_lgb["test_lgbm3_et_reg"]),
        ("xgb1_d6", d_xgb["oof_xgb1"], d_xgb["test_xgb1"]),
        ("xgb2_d5_reg", d_xgb["oof_xgb2"], d_xgb["test_xgb2"]),
        ("lr_quantile", d_nb["oof_lr"], d_nb["test_lr"]),
        ("mlp_tabular", d_nb["oof_mlp"], d_nb["test_mlp"]),
    ]
    m_names = [m[0] for m in models]
    OOF_P = np.column_stack([m[1] for m in models])
    TEST_P = np.column_stack([m[2] for m in models])

    OOF_L = logit(np.clip(OOF_P, 1e-6, 1.0 - 1e-6))
    TEST_L = logit(np.clip(TEST_P, 1e-6, 1.0 - 1e-6))

    OOF_R = np.column_stack([rankdata(OOF_P[:, j]) / len(OOF_P) for j in range(OOF_P.shape[1])])
    TEST_R = np.column_stack([rankdata(TEST_P[:, j]) / len(TEST_P) for j in range(TEST_P.shape[1])])

    fold_va_idxs = [va_idx for va_idx, *_ in bundle["folds"]]
    fold_ids = np.zeros(len(y_oof), dtype=np.int32)
    for f_i, va_idx in enumerate(fold_va_idxs):
        fold_ids[va_idx] = f_i

    def _eval_pred(oof_pred: np.ndarray) -> dict[str, float]:
        og, auc, g_may, g_jun, g_ago = _monthly_summary(y_oof, fechas_oof, oof_pred)
        fg = [gini_score(y_oof[idx], oof_pred[idx]) for idx in fold_va_idxs]
        return {
            "oof_gini": og,
            "oof_auc": auc,
            "fold_std": float(np.std(fg)),
            "gini_may": g_may,
            "gini_jun": g_jun,
            "gini_ago": g_ago,
        }

    def _fit_simplex_weights_fast(X_mat: np.ndarray, y_vec: np.ndarray, is_logit: bool = True) -> np.ndarray:
        k = X_mat.shape[1]
        n = len(y_vec)
        if is_logit:
            def _logloss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
                s = X_mat @ w
                loss = float(np.mean(np.logaddexp(0.0, s) - y_vec * s) + 1e-4 * np.sum(w * w))
                grad = (X_mat.T @ (expit(s) - y_vec)) / n + 2e-4 * w
                return loss, grad

            res_ll = minimize(
                _logloss_and_grad,
                np.ones(k) / k,
                jac=True,
                method="L-BFGS-B",
                bounds=[(0.0, 2.0)] * k,
                options={"maxiter": 60},
            )
            w0 = np.clip(res_ll.x, 1e-4, None)
        else:
            w_raw, _ = nnls(X_mat, y_vec.astype(np.float64))
            w0 = np.clip(w_raw, 1e-4, None)
        w0 = w0 / w0.sum()

        def _neg_gini(z: np.ndarray) -> float:
            w = np.exp(z - np.max(z))
            w = w / w.sum()
            return -gini_score(y_vec, X_mat @ w)

        z0 = np.log(w0)
        val0 = _neg_gini(z0)
        res_g = minimize(_neg_gini, z0, method="Nelder-Mead", options={"maxfev": 80, "xatol": 5e-3, "fatol": 1e-6})
        if res_g.fun < val0:
            w_best = np.exp(res_g.x - np.max(res_g.x))
            return w_best / w_best.sum()
        return w0

    def _nested_weighted_oof(
        X_oof: np.ndarray, X_te: np.ndarray, col_idxs: list[int], is_logit: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xo = X_oof[:, col_idxs]
        Xt = X_te[:, col_idxs]
        oof_nested = np.zeros(len(y_oof), dtype=np.float64)
        te_nested = np.zeros(len(X_te), dtype=np.float64)
        ws = []
        for f_i in range(5):
            tr_m = fold_ids != f_i
            va_m = fold_ids == f_i
            wf = _fit_simplex_weights_fast(Xo[tr_m], y_oof[tr_m], is_logit=is_logit)
            ws.append(wf)
            oof_nested[va_m] = expit(Xo[va_m] @ wf) if is_logit else (Xo[va_m] @ wf)
            te_nested += (expit(Xt @ wf) if is_logit else (Xt @ wf)) / 5.0
        return oof_nested, te_nested, np.mean(ws, axis=0)

    gbdt_idx = [0, 1, 2, 3, 4]
    all_idx = [0, 1, 2, 3, 4, 5, 6]

    cands: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    w_c1 = np.array([0.40, 0.40, 0.20])
    cands["C1: Solo LightGBM (40/40/20 prob)"] = (OOF_P[:, :3] @ w_c1, TEST_P[:, :3] @ w_c1)

    w_c2 = np.array([0.50, 0.50])
    cands["C2: Solo XGBoost (50/50 prob)"] = (OOF_P[:, 3:5] @ w_c2, TEST_P[:, 3:5] @ w_c2)

    cands["C3: Promedio simple GBDTs (prob)"] = (OOF_P[:, gbdt_idx].mean(axis=1), TEST_P[:, gbdt_idx].mean(axis=1))
    cands["C4: Promedio simple GBDTs (logit)"] = (
        expit(OOF_L[:, gbdt_idx].mean(axis=1)),
        expit(TEST_L[:, gbdt_idx].mean(axis=1)),
    )
    cands["C5: Promedio simple GBDTs (rank)"] = (OOF_R[:, gbdt_idx].mean(axis=1), TEST_R[:, gbdt_idx].mean(axis=1))

    oof_c6, te_c6, _ = _nested_weighted_oof(OOF_L, TEST_L, gbdt_idx, is_logit=True)
    cands["C6: GBDTs pesos óptimos anidados (logit)"] = (oof_c6, te_c6)

    w_c7 = np.array([0.14, 0.28, 0.14, 0.20, 0.16, 0.04, 0.04])
    cands["C7: GBDTs (92%) + LR/MLP (8%) fijo (logit)"] = (expit(OOF_L @ w_c7), expit(TEST_L @ w_c7))

    oof_c8, te_c8, _ = _nested_weighted_oof(OOF_L, TEST_L, all_idx, is_logit=True)
    cands["C8: Multi-Familia 7 modelos óptimos (logit)"] = (oof_c8, te_c8)

    oof_c9, te_c9, _ = _nested_weighted_oof(OOF_R, TEST_R, all_idx, is_logit=False)
    cands["C9: Rank Blending 7 modelos óptimos"] = (oof_c9, te_c9)

    w_hedge = np.array([0.05, 0.20, 0.30, 0.12, 0.21, 0.06, 0.06])
    cands["Hedge (Envío 3): Ultra-Reg + 12% No-Árbol (prob)"] = (OOF_P @ w_hedge, TEST_P @ w_hedge)

    rows = []
    for label, (o_p, _t_p) in cands.items():
        rows.append({"combinacion": label, **_eval_pred(o_p)})
    ens_df = pd.DataFrame(rows).sort_values("oof_gini", ascending=False, ignore_index=True)
    print("\n--- Resumen Modelos Base ---")
    for name, o_arr, _ in models:
        m = _eval_pred(o_arr)
        print(
            f"  {name:14s} | OOF Gini={m['oof_gini']:.6f} | AUC={m['oof_auc']:.6f} "
            f"| May={m['gini_may']:.4f} Jun={m['gini_jun']:.4f} Ago={m['gini_ago']:.4f}"
        )

    print("\n--- Torneo de Combinaciones ---")
    print(ens_df.to_string(index=False))

    SUBMISSIONS_DIR.mkdir(exist_ok=True)
    exports = [
        ("sub_v2_1_gbdt_logit.csv", "C3: Promedio simple GBDTs (prob)"),
        ("sub_v2_2_multifam_logit.csv", "C7: GBDTs (92%) + LR/MLP (8%) fijo (logit)"),
        ("sub_v2_3_ultrareg_hedge.csv", "Hedge (Envío 3): Ultra-Reg + 12% No-Árbol (prob)"),
    ]
    print("\n--- Exportación y Auditoría de Envíos ---")
    for fname, key in exports:
        o_pred, t_pred = cands[key]
        m = _eval_pred(o_pred)
        pred_df = pl.DataFrame({ID_COL: test_v2[ID_COL], "PROBABILIDAD": t_pred})
        sub = sample_sub.select([ID_COL]).join(pred_df, on=ID_COL, how="left")

        assert sub.height == sample_sub.height, f"Filas distintas en {fname}"
        assert sub.columns == sample_sub.columns, f"Columnas distintas en {fname}"
        assert sub[ID_COL].equals(sample_sub[ID_COL]), f"Orden ID distinto en {fname}"
        assert sub["PROBABILIDAD"].null_count() == 0, f"Nulos en {fname}"
        arr = sub["PROBABILIDAD"].to_numpy()
        assert np.isfinite(arr).all(), f"Infinitos en {fname}"
        assert (arr >= 0.0).all() and (arr <= 1.0).all(), f"Fuera de [0, 1] en {fname}"

        out_path = SUBMISSIONS_DIR / fname
        sub.write_csv(out_path)
        print(
            f"  OK {fname:28s} | Gini={m['oof_gini']:.6f} | AUC={m['oof_auc']:.6f} "
            f"| mean={arr.mean():.4f} std={arr.std():.4f} min={arr.min():.4f} max={arr.max():.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Replicación pipeline oficial v2 (95 features, Plan 3c)")
    parser.add_argument(
        "--stage",
        choices=["base", "lgb", "xgb", "nonboost", "ensemble", "all"],
        default="all",
    )
    parser.add_argument(
        "--lgb-model",
        choices=["all", "lgbm1_gbdt", "lgbm2_et", "lgbm3_et_reg"],
        default="all",
    )
    parser.add_argument("--xgb-device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--force", action="store_true", help="Recalcula incluso si existe caché en oof_cache/")
    args = parser.parse_args()

    t0 = time.perf_counter()
    train_raw, test_raw, sample_sub = load_raw_data()
    tr_v2, te_v2 = build_feature_dataset(train_raw, test_raw)
    print(
        f"Datos listos en {time.perf_counter()-t0:.1f}s | train_v2={tr_v2.shape} | test_v2={te_v2.shape}",
        flush=True,
    )

    if args.stage == "base":
        run_stage_base(tr_v2)
        return

    bundle = build_plan3c_folds(tr_v2, te_v2)

    if args.stage in ("lgb", "all"):
        run_stage_lgb(bundle, force=args.force, model_name=args.lgb_model)
    if args.stage in ("xgb", "all"):
        run_stage_xgb(bundle, device=args.xgb_device, force=args.force)
    if args.stage in ("nonboost", "all"):
        run_stage_nonboost(bundle, force=args.force)
    if args.stage in ("ensemble", "all"):
        run_stage_ensemble(bundle, te_v2, sample_sub)


if __name__ == "__main__":
    main()
