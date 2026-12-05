"""Carga de base real de clientes (local o subida en sesión) y persistencia ligera de aprobaciones.

Sin datos sintéticos: en despliegue público (Streamlit Cloud) la app espera que el usuario cargue
su archivo de cartera (`scores_sep.parquet`, `portfolio_sep.parquet` o `.csv`) en la barra lateral.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
LOCAL_SCORES_PARQUET = ARTIFACTS_DIR / "scores_sep.parquet"
LOCAL_PORTFOLIO_PARQUET = ARTIFACTS_DIR / "portfolio_sep.parquet"
STATE_JSON_PATH = ARTIFACTS_DIR / "campanas_aprobadas.json"

NUMERIC_FEATURE_COLS = [
    "SOW_ENT",
    "DEUDA_OTRAS",
    "AVANCE_CUOTAS",
    "USO_TARJETA",
    "TASA_ACTUAL",
    "INGRESO",
    "RATIOSALDO_3M",
]


def normalizar_scores_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza `scores_sep.parquet`, `portfolio_sep.parquet` o un `.csv` al esquema estándar del agente."""
    out = pd.DataFrame(index=df.index)
    out["ID_REGISTRO"] = df["ID_REGISTRO"].astype(str)

    score_col = "PROBABILIDAD" if "PROBABILIDAD" in df.columns else "score"
    out["PROBABILIDAD"] = pd.to_numeric(df[score_col], errors="coerce").fillna(0.0).astype(np.float32)

    if "PASA_FILTRO_RIESGO" in df.columns:
        out["PASA_FILTRO_RIESGO"] = df["PASA_FILTRO_RIESGO"].astype(bool)
    elif "alerta_riesgo" in df.columns:
        out["PASA_FILTRO_RIESGO"] = ~df["alerta_riesgo"].astype(bool)
    elif "PEOR_CALIFICACION_RCC_ULT12M" in df.columns:
        no_norm = df["PEOR_CALIFICACION_RCC_ULT12M"].astype(str) != "0.NORMAL"
        atraso = pd.to_numeric(df.get("PEOR_ATRASO_RCC", 0), errors="coerce").fillna(0) > 0
        out["PASA_FILTRO_RIESGO"] = ~(no_norm | atraso)
    else:
        out["PASA_FILTRO_RIESGO"] = True

    # Mapeo flexible de columnas financieras reales
    col_aliases = {
        "SOW_ENT": ["SOW_ENT"],
        "DEUDA_OTRAS": ["DEUDA_OTRAS", "deuda_otras_ent", "deuda_otras_entidades"],
        "AVANCE_CUOTAS": ["AVANCE_CUOTAS", "AVANCE_MONTO_MAX"],
        "USO_TARJETA": ["USO_TARJETA", "MTOUSO_TARJETA_RCC"],
        "TASA_ACTUAL": ["TASA_ACTUAL", "TASA_MAXIMA_ACTUAL_ENT"],
        "INGRESO": ["INGRESO"],
        "RATIOSALDO_3M": ["RATIOSALDO_3M", "RATIOSALDO_RCC_3M"],
    }
    for target_col, aliases in col_aliases.items():
        found = next((a for a in aliases if a in df.columns), None)
        if found is not None:
            out[target_col] = pd.to_numeric(df[found], errors="coerce").astype(np.float32)
        elif target_col == "DEUDA_OTRAS" and {"SALCAP_TOT_RCC", "SALDO_VIGENTE"}.issubset(df.columns):
            val = pd.to_numeric(df["SALCAP_TOT_RCC"], errors="coerce") - pd.to_numeric(df["SALDO_VIGENTE"], errors="coerce")
            out[target_col] = val.clip(lower=0.0).astype(np.float32)
        else:
            out[target_col] = np.nan

    for r_col in ("RAZON_1", "RAZON_2", "RAZON_3"):
        if r_col in df.columns:
            out[r_col] = df[r_col].astype(str)
        else:
            out[r_col] = ""

    return out


@st.cache_data(show_spinner="Cargando cartera puntuada...")
def cargar_scores_local() -> tuple[pd.DataFrame | None, str]:
    """Carga cartera real desde disco local si existe; en nube pública devuelve None hasta subir archivo."""
    if LOCAL_SCORES_PARQUET.exists():
        df = pd.read_parquet(LOCAL_SCORES_PARQUET)
        return normalizar_scores_df(df), f"Cartera local ({len(df):,} clientes)".replace(",", " ")
    if LOCAL_PORTFOLIO_PARQUET.exists():
        df = pd.read_parquet(LOCAL_PORTFOLIO_PARQUET)
        return normalizar_scores_df(df), f"Cartera local ({len(df):,} clientes)".replace(",", " ")
    return None, "Pendiente de carga"


def leer_archivo_subido(uploaded_file: Any) -> pd.DataFrame:
    """Lee un archivo `.parquet` o `.csv` subido en la barra lateral y lo normaliza."""
    name = getattr(uploaded_file, "name", "").lower()
    raw = uploaded_file.getvalue()
    if name.endswith(".parquet"):
        df = pd.read_parquet(io.BytesIO(raw))
    else:
        df = pd.read_csv(io.BytesIO(raw))
    return normalizar_scores_df(df)


def cargar_estado_guardado() -> dict[str, Any]:
    """Lee plan IA, aprobaciones y mensajes desde `campanas_aprobadas.json` (si existe en local)."""
    if STATE_JSON_PATH.exists():
        try:
            return json.loads(STATE_JSON_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"plan_ia": None, "aprobadas": {}, "simulado": False}


def guardar_estado_local(estado: dict[str, Any]) -> None:
    """Persiste estado en `campanas_aprobadas.json` sin romper en entornos de solo lectura."""
    try:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        STATE_JSON_PATH.write_text(json.dumps(estado, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def limpiar_estado_local() -> None:
    """Elimina persistencia al pulsar 'Reiniciar demo'."""
    try:
        if STATE_JSON_PATH.exists():
            STATE_JSON_PATH.unlink()
    except Exception:
        pass
