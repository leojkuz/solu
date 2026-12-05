"""Genera `mvp/artifacts/scores_sep.parquet` con las 68,248 predicciones REALES de Septiembre 2025
y las 3 razones principales TreeSHAP en lenguaje simple (`RAZON_1`, `RAZON_2`, `RAZON_3`) para cada cliente.

Ejecución:
    python mvp/build_scores_sep.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "mvp" / "artifacts"

# Traducción directa de variables del modelo a razones cortas y claras en lenguaje de negocio
REASON_POS: dict[str, str] = {
    "MTOUSO_TARJETA_RCC": "Alto uso de tarjetas de crédito en el sistema",
    "SOW_ENT": "Baja participación de nuestra entidad en su deuda",
    "SALCAP_TOT_RCC": "Alta deuda activa en el sistema financiero",
    "SALDO_VIGENTE": "Saldo vigente relevante con el banco",
    "deuda_otras_entidades": "Deuda alta en otras entidades financieras",
    "NROENT_DIR_CONSUMO_RCC_3M": "Múltiples entidades con crédito de consumo reciente",
    "NROENT_TOT_RCC": "Opera activamente con varios bancos/cajas",
    "NROENT_USO_TARJ_RCC": "Usa tarjetas de crédito en varias entidades",
    "PROM_INC_RCC_ULT60M": "Historial frecuente de incremento de deuda",
    "TASA_MAXIMA_ACTUAL_ENT": "Tasa actual con margen de mejora",
    "TASA_MIN_ENT": "Perfil sensible a tasa de interés",
    "AVANCE_MONTO_MAX": "Buen avance en el pago de sus cuotas actuales",
    "MESES_PENDIENTES_MAX": "Pocas cuotas pendientes para terminar su crédito",
    "INGRESO": "Capacidad de ingreso mensual favorable",
    "MONTO_DESEMBOLSADO_ENT": "Historial de desembolso previo importante",
    "SALDO_CONSUMO_PROM_RCC_ULT3M": "Demanda activa de crédito de consumo (últ. 3m)",
    "RATIOSALDO_RCC_3M": "Su deuda en el sistema viene creciendo",
    "SALDO_CMAC_ENTRE_SALDOTOT": "Concentración de deuda en cajas municipales",
    "tarjeta_sobre_ingreso": "Uso intenso de tarjeta respecto a su ingreso",
    "tarjeta_sobre_inc_rcc": "Mayor dinamismo reciente en tarjetas",
    "deuda_rcc_sobre_ingreso": "Alto apalancamiento en el sistema financiero",
    "velocidad_inc_sobre_deuda": "Ritmo acelerado de nuevo endeudamiento",
    "uso_prom_por_tarjeta": "Ticket promedio elevado por tarjeta activa",
    "consumo_3m_sobre_ingreso": "Fuerte demanda de consumo reciente vs ingreso",
    "pct_tarjeta_en_rcc": "Alta proporción de deuda en tarjetas",
    "ratio_saldo_vs_desembolsado": "Proporción de crédito ya amortizado",
    "NRO_DESEMBOLSOS_ENT_ULT60M": "Cliente recurrente en créditos del banco",
    "freq_desembolsos_ent": "Alta frecuencia histórica de renovación",
    "EDAD": "Tramo de edad con alta demanda de crédito",
    "ANTIGÜEDAD_SF": "Experiencia consolidada en el sistema financiero",
}

REASON_NEG: dict[str, str] = {
    "MTOUSO_TARJETA_RCC": "Sin uso relevante de tarjetas en el sistema",
    "SOW_ENT": "Mayor parte de su deuda concentrada en el banco",
    "deuda_otras_entidades": "Poca deuda fuera de nuestra entidad",
    "NROENT_TOT_RCC": "Opera con pocas entidades financieras",
    "PROM_INC_RCC_ULT60M": "Bajo ritmo histórico de endeudamiento",
    "AVANCE_MONTO_MAX": "Crédito recién iniciado (bajo avance de cuotas)",
    "MESES_PENDIENTES_MAX": "Aún le quedan muchas cuotas por pagar",
    "NRO_DESEMBOLSOS_ENT_ULT60M": "Poca recurrencia previa de créditos",
    "SALCAP_TOT_RCC": "Bajo endeudamiento en el sistema financiero",
    "SALDO_CONSUMO_PROM_RCC_ULT3M": "Baja actividad reciente en consumo",
}


def main() -> None:
    t0 = time.perf_counter()
    pq_path = ARTIFACTS_DIR / "portfolio_sep.parquet"
    meta_path = ARTIFACTS_DIR / "live_meta.json"
    booster_path = ARTIFACTS_DIR / "live_booster.txt"

    df = pd.read_parquet(pq_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    booster = lgb.Booster(model_file=str(booster_path))

    feature_cols: list[str] = meta["feature_cols"]
    cat_categories: dict[str, list[str]] = meta["cat_categories"]

    print(f"Calculando TreeSHAP real sobre {len(df):,} clientes...")
    X = df[feature_cols].copy()
    for c, cats in cat_categories.items():
        X[c] = X[c].astype(pd.CategoricalDtype(categories=cats, ordered=False))

    # TreeSHAP nativo de LightGBM: shape (n_rows, n_features + 1), última col es bias
    shap_vals = booster.predict(X, pred_contrib=True)[:, :-1]
    abs_shap = np.abs(shap_vals)
    # Índices de los 3 mayores impactos por fila (ordenados de mayor a menor)
    top3_idx = np.argpartition(-abs_shap, 3, axis=1)[:, :3]
    row_arange = np.arange(len(df))[:, None]
    order = np.argsort(-abs_shap[row_arange, top3_idx], axis=1)
    top3_idx = top3_idx[row_arange, order]
    top3_signs = shap_vals[row_arange, top3_idx] >= 0

    feat_arr = np.array(feature_cols)
    r_lists: list[list[str]] = [[], [], []]
    for k in range(3):
        f_names = feat_arr[top3_idx[:, k]]
        signs = top3_signs[:, k]
        col_reasons = []
        for fn, is_pos in zip(f_names, signs):
            if is_pos:
                col_reasons.append(REASON_POS.get(fn, f"Señal positiva en {fn.lower()}"))
            else:
                col_reasons.append(REASON_NEG.get(fn, REASON_POS.get(fn, f"Factor moderador en {fn.lower()}")))
        r_lists[k] = col_reasons

    # Reglas limpias calibradas sobre la distribución real de Septiembre 2025
    q80 = float(df["score"].quantile(0.80))
    q70 = float(df["score"].quantile(0.70))
    prob_alta = df["score"] >= q80
    prob_media = (df["score"] >= q70) & (~prob_alta)
    deuda_banco_alta = df["SOW_ENT"].fillna(100.0) >= 50.0
    avance_alto = df["AVANCE_MONTO_MAX"].fillna(0.0) >= 50.0
    deuda_otras_crece = (df["RATIOSALDO_RCC_3M"].fillna(1.0) > 1.02) | (df["deuda_otras_ent"] > df["SALDO_VIGENTE"].fillna(0.0))
    pasa_riesgo = ~df["alerta_riesgo"].astype(bool)

    scores_df = pd.DataFrame(
        {
            "ID_REGISTRO": df["ID_REGISTRO"].astype(str),
            "PROBABILIDAD": df["score"].astype(np.float32),
            "PROB_ALTA": prob_alta.astype(bool),
            "PROB_MEDIA": prob_media.astype(bool),
            "DEUDA_EN_BANCO_ALTA": deuda_banco_alta.astype(bool),
            "AVANCE_CUOTAS_ALTO": avance_alto.astype(bool),
            "DEUDA_OTRAS_CRECE": deuda_otras_crece.astype(bool),
            "PASA_FILTRO_RIESGO": pasa_riesgo.astype(bool),
            "RAZON_1": r_lists[0],
            "RAZON_2": r_lists[1],
            "RAZON_3": r_lists[2],
            "SOW_ENT": pd.to_numeric(df["SOW_ENT"], errors="coerce").astype(np.float32),
            "DEUDA_OTRAS": pd.to_numeric(df["deuda_otras_ent"], errors="coerce").astype(np.float32),
            "AVANCE_CUOTAS": pd.to_numeric(df["AVANCE_MONTO_MAX"], errors="coerce").astype(np.float32),
            "USO_TARJETA": pd.to_numeric(df["MTOUSO_TARJETA_RCC"], errors="coerce").astype(np.float32),
            "TASA_ACTUAL": pd.to_numeric(df["TASA_MAXIMA_ACTUAL_ENT"], errors="coerce").astype(np.float32),
            "INGRESO": pd.to_numeric(df["INGRESO"], errors="coerce").astype(np.float32),
            "RATIOSALDO_3M": pd.to_numeric(df["RATIOSALDO_RCC_3M"], errors="coerce").astype(np.float32),
        }
    )

    out_path = ARTIFACTS_DIR / "scores_sep.parquet"
    scores_df.to_parquet(out_path, index=False, compression="zstd")
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Guardado {out_path} ({len(scores_df):,} filas, {sz_mb:.2f} MB) en {time.perf_counter() - t0:.2f}s.")
    print("Ejemplo de top 3 filas:")
    print(scores_df.sort_values("PROBABILIDAD", ascending=False).head(3).to_string(index=False))


if __name__ == "__main__":
    main()
