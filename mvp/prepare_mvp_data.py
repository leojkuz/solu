"""Prepara todos los artefactos livianos (.parquet y .joblib) para el MVP en Streamlit.

Ejecutar una sola vez desde la raíz del repositorio:
    python mvp/prepare_mvp_data.py
"""

from __future__ import annotations

import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from src.config import CAT_COLS, CLEAN_MONTHS, DATE_COL, DROP_COLS, ID_COL, SEED, TARGET_COL, load_raw_data
from src.features import add_capacity_ticket_features, add_credit_ratios, build_feature_dataset

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"

# Pesos fijos oficiales de Modelo 2 (C7)
MODELO2_WEIGHTS = np.array([0.14, 0.28, 0.14, 0.20, 0.16, 0.04, 0.04], dtype=np.float64)

MONTH_LABELS = {
    "2025-05-31": "2025-05 (Mayo)",
    "2025-06-30": "2025-06 (Junio)",
    "2025-07-31": "2025-07 (Julio · Anómalo)",
    "2025-08-31": "2025-08 (Agosto)",
    "2025-09-30": "2025-09 (Septiembre · Test)",
}

# Variables monitoreadas mes a mes para cálculo de drift (PSI)
DRIFT_COLS = [
    "SOW_ENT",
    "SALCAP_TOT_RCC",
    "SALDO_VIGENTE",
    "MTOUSO_TARJETA_RCC",
    "TASA_MAXIMA_ACTUAL_ENT",
    "AVANCE_MONTO_MAX",
    "INGRESO",
    "NROENT_DIR_CONSUMO_RCC_3M",
]


def _compute_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index (PSI) robusto entre dos distribuciones numéricas."""
    r = ref[np.isfinite(ref)]
    c = cur[np.isfinite(cur)]
    if len(r) < 50 or len(c) < 50:
        return 0.0
    edges = np.unique(np.quantile(r, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    r_cnt, _ = np.histogram(r, bins=edges)
    c_cnt, _ = np.histogram(c, bins=edges)
    r_pct = np.clip(r_cnt / max(len(r), 1), 1e-4, 1.0)
    c_pct = np.clip(c_cnt / max(len(c), 1), 1e-4, 1.0)
    return float(np.sum((c_pct - r_pct) * np.log(c_pct / r_pct)))


def _assign_playbook(df: pd.DataFrame, score_col: str, q80: float) -> pd.Series:
    cond_top20 = df[score_col] >= q80
    cond_clean = (df["PEOR_CALIFICACION_RCC_ULT12M"] == "0.NORMAL") & (df["PEOR_ATRASO_RCC"].fillna(0) <= 0)
    cond_low_sow = df["SOW_ENT"].fillna(100.0) < 50.0
    return pd.Series(
        np.select(
            [
                cond_top20 & cond_clean & cond_low_sow,
                cond_top20 & cond_clean & (~cond_low_sow),
                cond_top20 & (~cond_clean),
            ],
            [
                "Compra de Deuda",
                "Renovación / Ampliación",
                "Bloqueo por Riesgo",
            ],
            default="Canal Digital (Bajo Costo)",
        ),
        index=df.index,
    )


def _add_single_month_features(df_raw: pl.DataFrame) -> pl.DataFrame:
    """Features instantáneas fila a fila (sin historial multi-mes) para scoring en vivo de CSVs nuevos."""
    return add_capacity_ticket_features(add_credit_ratios(df_raw))


def _fit_live_scorer(train_raw: pl.DataFrame) -> dict[str, Any]:
    """Entrena un LightGBM liviano sobre cortes limpios para:
    1) Explicaciones TreeSHAP exactas por cliente en el MVP.
    2) Puntuar en vivo cualquier CSV nuevo de un mes futuro cargado por el usuario.
    """
    t0 = time.perf_counter()
    clean_pl = train_raw.filter(pl.col(DATE_COL).is_in(list(CLEAN_MONTHS)))
    feat_pl = _add_single_month_features(clean_pl)

    excluded = set(DROP_COLS)
    feature_cols = [c for c in feat_pl.columns if c not in excluded]
    cat_cols = [c for c in CAT_COLS if c in feature_cols]

    # Split temporal simple May+Jun -> Ago para early stopping rápido
    tr_pl = feat_pl.filter(pl.col(DATE_COL) != "2025-08-31")
    va_pl = feat_pl.filter(pl.col(DATE_COL) == "2025-08-31")

    X_tr = tr_pl.select(feature_cols).to_pandas()
    X_va = va_pl.select(feature_cols).to_pandas()
    y_tr = tr_pl[TARGET_COL].to_pandas().astype("int8")
    y_va = va_pl[TARGET_COL].to_pandas().astype("int8")

    cat_categories: dict[str, list[str]] = {}
    for c in cat_cols:
        cats = [str(v) for v in X_tr[c].dropna().unique().tolist()]
        cat_categories[c] = cats
        dtype = pd.CategoricalDtype(categories=cats, ordered=False)
        X_tr[c] = X_tr[c].astype(dtype)
        X_va[c] = X_va[c].astype(dtype)

    model = lgb.LGBMClassifier(
        objective="binary",
        metric="auc",
        learning_rate=0.04,
        n_estimators=900,
        extra_trees=True,
        max_depth=6,
        num_leaves=31,
        min_child_samples=120,
        colsample_bytree=0.55,
        subsample=0.80,
        subsample_freq=1,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )

    fit_params = inspect.signature(model.fit).parameters
    kwargs: dict[str, Any] = {
        "categorical_feature": cat_cols,
        "callbacks": [lgb.early_stopping(60, verbose=False)],
    }
    if "eval_X" in fit_params:
        kwargs["eval_X"] = X_va
        kwargs["eval_y"] = y_va
    else:
        kwargs["eval_set"] = [(X_va, y_va)]
    model.fit(X_tr, y_tr, **kwargs)

    va_auc = float(roc_auc_score(y_va, model.predict_proba(X_va)[:, 1]))
    print(f"Live scorer LightGBM entrenado en {time.perf_counter()-t0:.1f}s | iter={model.best_iteration_} | Ago AUC={va_auc:.4f}", flush=True)

    # Medianas de referencia de la cartera (para comparar un cliente contra el cliente típico)
    num_cols = [c for c in feature_cols if c not in cat_cols]
    medians = {c: float(X_tr[c].median()) for c in num_cols if X_tr[c].notna().any()}

    return {
        "model": model,
        "feature_cols": feature_cols,
        "cat_cols": cat_cols,
        "cat_categories": cat_categories,
        "medians": medians,
        "val_auc_ago": va_auc,
    }


def _load_modelo2_preds() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    d_lgb = np.load(ROOT / "oof_cache" / "lgb_v2_3profiles.npz", allow_pickle=True)
    d_xgb = np.load(ROOT / "oof_cache" / "xgb_v2.npz", allow_pickle=True)
    d_nb = np.load(ROOT / "oof_cache" / "nonboost_v2.npz", allow_pickle=True)

    OOF_P = np.column_stack([
        d_lgb["oof_lgbm1_gbdt"],
        d_lgb["oof_lgbm2_et"],
        d_lgb["oof_lgbm3_et_reg"],
        d_xgb["oof_xgb1"],
        d_xgb["oof_xgb2"],
        d_nb["oof_lr"],
        d_nb["oof_mlp"],
    ])
    TEST_P = np.column_stack([
        d_lgb["test_lgbm1_gbdt"],
        d_lgb["test_lgbm2_et"],
        d_lgb["test_lgbm3_et_reg"],
        d_xgb["test_xgb1"],
        d_xgb["test_xgb2"],
        d_nb["test_lr"],
        d_nb["test_mlp"],
    ])
    oof_p = expit(logit(np.clip(OOF_P, 1e-6, 1.0 - 1e-6)) @ MODELO2_WEIGHTS)
    test_p = expit(logit(np.clip(TEST_P, 1e-6, 1.0 - 1e-6)) @ MODELO2_WEIGHTS)
    return oof_p, test_p, d_lgb["y_true"], d_lgb["fechas"]


def main() -> None:
    t0 = time.perf_counter()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    train_raw, test_raw, _ = load_raw_data()
    oof_p, test_p, y_oof, fechas_oof = _load_modelo2_preds()

    # 1. Live scorer en formato 100% portable (Python 3.11–3.15, sin pickle/joblib)
    live_bundle = _fit_live_scorer(train_raw)
    live_bundle["model"].booster_.save_model(str(ARTIFACTS_DIR / "live_booster.txt"))
    meta_out = {
        "feature_cols": live_bundle["feature_cols"],
        "cat_cols": live_bundle["cat_cols"],
        "cat_categories": live_bundle["cat_categories"],
        "medians": live_bundle["medians"],
        "val_auc_ago": live_bundle["val_auc_ago"],
    }
    (ARTIFACTS_DIR / "live_meta.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. Construir cartera de Septiembre (68,248 clientes) con score oficial Modelo 2
    sep_feat = _add_single_month_features(test_raw).to_pandas()
    sep_feat["score"] = test_p
    sep_feat["decil"] = pd.qcut(sep_feat["score"], 10, labels=list(range(1, 11))).astype(int)
    sep_feat["deuda_otras_ent"] = (sep_feat["SALCAP_TOT_RCC"] - sep_feat["SALDO_VIGENTE"]).clip(lower=0.0)
    sep_feat["es_no_normal"] = sep_feat["PEOR_CALIFICACION_RCC_ULT12M"] != "0.NORMAL"
    sep_feat["tiene_atraso"] = sep_feat["PEOR_ATRASO_RCC"].fillna(0) > 0
    sep_feat["alerta_riesgo"] = sep_feat["es_no_normal"] | sep_feat["tiene_atraso"]
    q80_sep = float(sep_feat["score"].quantile(0.80))
    sep_feat["playbook"] = _assign_playbook(sep_feat, "score", q80_sep)
    sep_feat.to_parquet(ARTIFACTS_DIR / "portfolio_sep.parquet", index=False, compression="zstd")
    print(f"Guardado portfolio_sep.parquet ({len(sep_feat):,} filas, zstd)", flush=True)

    # Muestra de 600 filas reales de septiembre para pruebas rápidas de carga de "nuevo mes"
    test_raw.sample(n=600, seed=SEED).write_csv(ARTIFACTS_DIR / "sample_nuevo_mes.csv")

    # 3. Resumen mensual real de los 5 meses (May, Jun, Jul, Ago, Sep) con drift PSI vs mes previo
    train_pd = train_raw.to_pandas()
    train_pd["deuda_otras_ent"] = (train_pd["SALCAP_TOT_RCC"] - train_pd["SALDO_VIGENTE"]).clip(lower=0.0)
    train_pd["alerta_riesgo"] = (train_pd["PEOR_CALIFICACION_RCC_ULT12M"] != "0.NORMAL") | (
        train_pd["PEOR_ATRASO_RCC"].fillna(0) > 0
    )

    # Adjuntar oof_score a May/Jun/Ago y score live a Julio solo como referencia visual
    clean_mask = train_pd[DATE_COL].isin(CLEAN_MONTHS)
    train_pd["score"] = np.nan
    train_pd.loc[clean_mask, "score"] = oof_p

    jul_pl = train_raw.filter(pl.col(DATE_COL) == "2025-07-31")
    jul_X = _add_single_month_features(jul_pl).select(live_bundle["feature_cols"]).to_pandas()
    for c, cats in live_bundle["cat_categories"].items():
        jul_X[c] = jul_X[c].astype(pd.CategoricalDtype(categories=cats, ordered=False))
    train_pd.loc[train_pd[DATE_COL] == "2025-07-31", "score"] = live_bundle["model"].predict_proba(jul_X)[:, 1]

    # Unificar 5 meses para tabla mensual y segmentos mensuales
    all_months_order = ["2025-05-31", "2025-06-30", "2025-07-31", "2025-08-31", "2025-09-30"]
    month_frames: dict[str, pd.DataFrame] = {
        m: train_pd[train_pd[DATE_COL] == m].copy() for m in all_months_order[:4]
    }
    sep_base = sep_feat.copy()
    sep_base[TARGET_COL] = np.nan
    month_frames["2025-09-30"] = sep_base

    monthly_rows = []
    seg_rows = []
    prev_df: pd.DataFrame | None = None

    for m in all_months_order:
        dfm = month_frames[m]
        q80_m = float(dfm["score"].quantile(0.80))
        dfm["playbook"] = _assign_playbook(dfm, "score", q80_m)
        has_target = dfm[TARGET_COL].notna().all()
        real_rate = float(dfm[TARGET_COL].mean()) if has_target else np.nan
        auc_m = float(roc_auc_score(dfm[TARGET_COL], dfm["score"])) if (has_target and m != "2025-07-31") else np.nan

        row = {
            "fecha": m,
            "mes_label": MONTH_LABELS[m],
            "es_anomalo": m == "2025-07-31",
            "es_test": m == "2025-09-30",
            "clientes": int(len(dfm)),
            "tasa_real_target": real_rate,
            "prob_media_m2": float(dfm["score"].mean()),
            "creditos_esperados": float(dfm["score"].sum()),
            "auc_oof": auc_m,
            "ingreso_med": float(dfm["INGRESO"].median()),
            "saldo_ent_med": float(dfm["SALDO_VIGENTE"].median()),
            "saldo_ent_total_M": float(dfm["SALDO_VIGENTE"].sum() / 1e6),
            "deuda_rcc_med": float(dfm["SALCAP_TOT_RCC"].median()),
            "deuda_otras_med": float(dfm["deuda_otras_ent"].median()),
            "deuda_otras_total_M": float(dfm["deuda_otras_ent"].sum() / 1e6),
            "sow_med": float(dfm["SOW_ENT"].median()),
            "pct_con_tarjeta": float((dfm["MTOUSO_TARJETA_RCC"].fillna(0) > 0).mean()),
            "uso_tarj_med_activos": float(dfm.loc[dfm["MTOUSO_TARJETA_RCC"].fillna(0) > 0, "MTOUSO_TARJETA_RCC"].median()),
            "tasa_med": float(dfm["TASA_MAXIMA_ACTUAL_ENT"].median()),
            "avance_med": float(dfm["AVANCE_MONTO_MAX"].median()),
            "meses_pend_med": float(dfm["MESES_PENDIENTES_MAX"].median()),
            "pct_alerta_riesgo": float(dfm["alerta_riesgo"].mean()),
            "clientes_alerta_top20": int((dfm["playbook"] == "Bloqueo por Riesgo").sum()),
            "clientes_compra_deuda": int((dfm["playbook"] == "Compra de Deuda").sum()),
            "deuda_afuera_compra_M": float(dfm.loc[dfm["playbook"] == "Compra de Deuda", "deuda_otras_ent"].sum() / 1e6),
            "clientes_renovacion": int((dfm["playbook"] == "Renovación / Ampliación").sum()),
        }

        # Calcular PSI vs mes anterior
        psi_vals = []
        for col in DRIFT_COLS:
            psi = _compute_psi(prev_df[col].to_numpy(dtype=float), dfm[col].to_numpy(dtype=float)) if prev_df is not None else 0.0
            row[f"psi_{col}"] = psi
            psi_vals.append(psi)
        row["psi_max"] = float(max(psi_vals)) if psi_vals else 0.0
        row["psi_score"] = (
            _compute_psi(prev_df["score"].to_numpy(dtype=float), dfm["score"].to_numpy(dtype=float))
            if prev_df is not None
            else 0.0
        )
        monthly_rows.append(row)

        for pb_name, grp in dfm.groupby("playbook", observed=False):
            seg_rows.append(
                {
                    "fecha": m,
                    "mes_label": MONTH_LABELS[m],
                    "playbook": pb_name,
                    "clientes": int(len(grp)),
                    "prob_media": float(grp["score"].mean()),
                    "creditos_esperados": float(grp["score"].sum()),
                    "saldo_ent_M": float(grp["SALDO_VIGENTE"].sum() / 1e6),
                    "deuda_otras_M": float(grp["deuda_otras_ent"].sum() / 1e6),
                    "tasa_med": float(grp["TASA_MAXIMA_ACTUAL_ENT"].median()),
                }
            )
        prev_df = dfm

    pd.DataFrame(monthly_rows).to_parquet(ARTIFACTS_DIR / "monthly_summary.parquet", index=False)
    pd.DataFrame(seg_rows).to_parquet(ARTIFACTS_DIR / "monthly_segments.parquet", index=False)

    # 4. Benchmarks OOF (deciles + curva de ganancia + equidad demográfica)
    tr_clean = train_pd[clean_mask].copy()
    tr_clean["decil"] = pd.qcut(tr_clean["score"], 10, labels=list(range(1, 11))).astype(int)
    base_rate = float(tr_clean[TARGET_COL].mean())

    dec_df = (
        tr_clean.groupby("decil", observed=False)
        .agg(
            clientes=(TARGET_COL, "size"),
            desembolsos_reales=(TARGET_COL, "sum"),
            tasa_real=(TARGET_COL, "mean"),
            prob_modelo2=("score", "mean"),
        )
        .sort_index(ascending=False)
        .reset_index()
    )
    dec_df["lift"] = dec_df["tasa_real"] / base_rate
    dec_df["captura_acum"] = dec_df["desembolsos_reales"].cumsum() / dec_df["desembolsos_reales"].sum()
    dec_df.to_parquet(ARTIFACTS_DIR / "oof_deciles.parquet", index=False)

    # Curva de ganancia (100 puntos: Modelo 2 vs Regla Avance vs Regla Tarjeta vs Azar)
    pcts = np.linspace(0.01, 1.0, 100)
    y_np = tr_clean[TARGET_COL].to_numpy()

    def _curve(col: str) -> tuple[np.ndarray, np.ndarray]:
        order = tr_clean[col].fillna(-1e12).to_numpy().argsort()[::-1]
        y_ord = y_np[order]
        cum_pos = np.cumsum(y_ord)
        idx = np.clip((pcts * len(y_ord)).astype(int) - 1, 0, len(y_ord) - 1)
        capture = cum_pos[idx] / y_ord.sum()
        conv = cum_pos[idx] / (idx + 1)
        return capture, conv

    cap_m2, conv_m2 = _curve("score")
    cap_av, conv_av = _curve("AVANCE_MONTO_MAX")
    cap_tj, conv_tj = _curve("MTOUSO_TARJETA_RCC")

    pd.DataFrame(
        {
            "pct_contactado": pcts,
            "cap_modelo2": cap_m2,
            "conv_modelo2": conv_m2,
            "cap_regla_avance": cap_av,
            "conv_regla_avance": conv_av,
            "cap_regla_tarjeta": cap_tj,
            "conv_regla_tarjeta": conv_tj,
            "cap_azar": pcts,
            "conv_azar": np.full_like(pcts, base_rate),
        }
    ).to_parquet(ARTIFACTS_DIR / "oof_gain_curve.parquet", index=False)

    # Auditoría de equidad (Género y Edad)
    q80_oof = float(tr_clean["score"].quantile(0.80))
    eq_rows = []
    for g_val, grp in tr_clean.groupby("GENERO", dropna=False):
        eq_rows.append(
            {
                "dimension": "Género",
                "grupo": str(g_val),
                "clientes": int(len(grp)),
                "tasa_real": float(grp[TARGET_COL].mean()),
                "prob_media": float(grp["score"].mean()),
                "auc": float(roc_auc_score(grp[TARGET_COL], grp["score"])),
                "pct_en_top20": float((grp["score"] >= q80_oof).mean()),
            }
        )
    tr_clean["edad_tramo"] = pd.cut(tr_clean["EDAD"], [0, 30, 45, 60, 120], labels=["<=30", "31-45", "46-60", "61+"])
    for e_val, grp in tr_clean.groupby("edad_tramo", observed=False):
        eq_rows.append(
            {
                "dimension": "Edad",
                "grupo": str(e_val),
                "clientes": int(len(grp)),
                "tasa_real": float(grp[TARGET_COL].mean()),
                "prob_media": float(grp["score"].mean()),
                "auc": float(roc_auc_score(grp[TARGET_COL], grp["score"])),
                "pct_en_top20": float((grp["score"] >= q80_oof).mean()),
            }
        )
    pd.DataFrame(eq_rows).to_parquet(ARTIFACTS_DIR / "oof_fairness.parquet", index=False)

    print(f"Artefactos MVP listos en {ARTIFACTS_DIR} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
