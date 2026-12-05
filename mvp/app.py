"""CrediPulse IA · Campañas personalizadas (Gerente → Asesor comercial → Cierre y WhatsApp).

Flujo de extremo a extremo en dos roles claros:
  1. 👔 Gerente: revisa el diagnóstico de la IA sobre los datos del mes (4 perfiles específicos,
     4 acciones sugeridas y su fundamento) y decide qué campañas aprobar o editar.
  2. 💼 Asesor comercial: recibe únicamente las campañas aprobadas por Gerencia en tres vistas:
     - 📤 Envío de mensajes: ubica clientes impactados y dispara envíos por WhatsApp / Push app.
     - 🔥 Cierre · Leads calientes: simula respuestas y genera Leads calientes desde los envíos.
     - 💬 Simulación WhatsApp: conversa en vivo (Gemini 3.5 Flash Lite) con cualquier Lead caliente
       hasta lograr el cierre/desembolso.
"""

from __future__ import annotations

import hashlib
import html
import os
import sys
import tomllib
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from mvp.agente import (
    descubrir_plan_campanas_ia,
    iniciar_chat_lead_ia,
    refinar_mensaje_con_ia,
    responder_como_cliente_ia,
    sugerir_respuesta_asesor_ia,
)
from mvp.campanas import (
    EXCLUIDO_BAJA,
    EXCLUIDO_RIESGO,
    aplicar_plan_campanas,
    generar_leads_calientes_simulados,
)
from mvp.datos import (
    ARTIFACTS_DIR,
    cargar_estado_guardado,
    cargar_scores_local,
    guardar_estado_local,
    leer_archivo_subido,
    limpiar_estado_local,
)

# ---------------------------------------------------------------------------
# 1. Configuración de página y estilos oscuros
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Campañas personalizadas · CrediPulse IA",
    page_icon="📣",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background-color: #16181c;
    color: #f0f2f5;
}

section[data-testid="stSidebar"] {
    background-color: #111317;
    border-right: 1px solid #262a31;
}

.block-container {
    padding-top: 1.0rem !important;
    padding-bottom: 2.2rem !important;
    max-width: 1320px !important;
}

/* Encabezado principal */
.top-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 11px;
    margin-bottom: 14px;
    border-bottom: 1px solid #2a2e36;
}
.top-header-left {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 16px;
    font-weight: 700;
    color: #f5f7fa;
    letter-spacing: -0.01em;
}
.top-header-right {
    font-size: 12px;
    color: #9ca3af;
    font-weight: 500;
}

/* Títulos de sección */
.hero-title {
    font-size: 24px;
    font-weight: 700;
    color: #ffffff;
    letter-spacing: -0.02em;
    margin-bottom: 4px;
}
.hero-subtitle {
    font-size: 13.5px;
    color: #9ca3af;
    margin-bottom: 14px;
}

/* Bloque ejecutivo de análisis IA para el Gerente */
.ia-brief-box {
    background: linear-gradient(135deg, #1d2625 0%, #1d2026 100%);
    border: 1px solid #2c4a42;
    border-radius: 12px;
    padding: 16px 18px;
    margin-bottom: 16px;
}
.ia-brief-tag {
    display: inline-block;
    font-size: 11px;
    font-weight: 600;
    color: #5DCAA5;
    background: #14362c;
    border: 1px solid #235c4a;
    border-radius: 999px;
    padding: 3px 10px;
    margin-bottom: 9px;
}
.ia-brief-text {
    font-size: 14px;
    color: #e6ecf2;
    line-height: 1.58;
    margin: 0;
}

/* KPIs */
.kpi-card {
    background-color: #21242a;
    border: 1px solid #2d313a;
    border-radius: 10px;
    padding: 12px 15px;
    min-height: 80px;
}
.kpi-label {
    font-size: 12px;
    color: #9ca3af;
    margin-bottom: 5px;
    font-weight: 500;
}
.kpi-value {
    font-size: 25px;
    font-weight: 700;
    line-height: 1.15;
    letter-spacing: -0.02em;
}

/* Título de sub-sección */
.section-title {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 15px;
    font-weight: 600;
    color: #f3f4f6;
    margin: 18px 0 11px 0;
}

/* Tarjetas de campaña (Gerente) */
div[data-testid="stVerticalBlockBorderWrapper"]:has(.camp-card-marker) {
    background-color: #1b1e23 !important;
    border: 1px solid #303540 !important;
    border-radius: 12px !important;
    padding: 15px 16px 13px 16px !important;
    margin-bottom: 14px !important;
}
div[data-testid="stVerticalBlockBorderWrapper"]:has(.camp-card-approved) {
    border: 1.5px solid #1D9E75 !important;
    background-color: #17211f !important;
}

.camp-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 7px;
}
.camp-name {
    font-size: 15.5px;
    font-weight: 700;
    color: #ffffff;
}
.camp-pill {
    font-size: 11px;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 999px;
    white-space: nowrap;
}
.camp-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    font-size: 12.5px;
    color: #b4bcc7;
    margin-bottom: 8px;
}
.camp-rule-chip {
    display: inline-block;
    font-size: 11.5px;
    color: #93c5fd;
    background: #172338;
    border: 1px solid #263c5e;
    border-radius: 6px;
    padding: 3px 8px;
    margin-bottom: 8px;
}
.camp-patron {
    font-size: 12.8px;
    color: #d1d5db;
    line-height: 1.45;
    margin-bottom: 5px;
}
.camp-decision {
    font-size: 12.8px;
    color: #9ce6cd;
    line-height: 1.45;
    margin-bottom: 10px;
}
.camp-quote {
    background-color: #23272f;
    border-left: 3px solid #3b4252;
    border-radius: 7px;
    padding: 10px 12px;
    font-size: 12.8px;
    color: #f3f4f6;
    line-height: 1.45;
    margin-bottom: 10px;
    min-height: 54px;
}
.camp-status-ok {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 13px;
    font-weight: 600;
    color: #5DCAA5;
    padding: 5px 0;
}

/* Banner de flujo */
.flow-banner {
    background: #152b24;
    border: 1px solid #1D9E75;
    border-radius: 10px;
    padding: 11px 15px;
    font-size: 13.2px;
    color: #d1fae5;
    margin: 6px 0 12px 0;
}

/* Barra de exclusiones */
.excl-bar {
    display: flex;
    align-items: center;
    gap: 10px;
    background-color: #1f2228;
    border: 1px solid #2e333d;
    border-radius: 10px;
    padding: 11px 15px;
    margin-top: 8px;
    margin-bottom: 14px;
    font-size: 12.8px;
    color: #c7ced8;
}
.excl-bar strong { color: #f3f4f6; }

/* Tarjeta de campaña en vista Asesor */
.asesor-camp-card {
    background-color: #1c2026;
    border: 1px solid #2e3440;
    border-radius: 10px;
    padding: 13px 15px;
    margin-bottom: 10px;
}
.asesor-camp-sent {
    border-color: #1D9E75;
    background-color: #16221f;
}

/* Ficha de cliente / lead */
.client-card {
    background-color: #1c2026;
    border: 1px solid #2f3542;
    border-radius: 12px;
    padding: 15px 16px;
    margin-bottom: 12px;
}
.shap-item {
    background-color: #242933;
    border-left: 3px solid #5DCAA5;
    border-radius: 6px;
    padding: 7px 10px;
    font-size: 12.5px;
    color: #e5e7eb;
    margin-bottom: 6px;
}

/* Simulador WhatsApp Dark */
.wa-shell {
    background-color: #0B141A;
    border: 1px solid #2A3942;
    border-radius: 14px;
    overflow: hidden;
    margin-bottom: 12px;
}
.wa-header {
    background-color: #202C33;
    padding: 12px 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid #2A3942;
}
.wa-avatar {
    width: 38px;
    height: 38px;
    border-radius: 50%;
    background: #00A884;
    color: #0B141A;
    font-weight: 700;
    font-size: 14px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}
.wa-chat-body {
    padding: 16px 18px;
    min-height: 320px;
    max-height: 460px;
    overflow-y: auto;
    background-color: #0B141A;
    background-image: radial-gradient(#182229 1px, transparent 1px);
    background-size: 18px 18px;
}
.wa-row-out {
    display: flex;
    justify-content: flex-end;
    margin-bottom: 10px;
}
.wa-row-in {
    display: flex;
    justify-content: flex-start;
    margin-bottom: 10px;
}
.wa-bubble-out {
    background-color: #005C4B;
    color: #E9EDEF;
    border-radius: 10px 2px 10px 10px;
    padding: 9px 13px 7px 13px;
    max-width: 78%;
    font-size: 13.5px;
    line-height: 1.42;
    box-shadow: 0 1px 2px rgba(0,0,0,0.35);
}
.wa-bubble-in {
    background-color: #202C33;
    color: #E9EDEF;
    border-radius: 2px 10px 10px 10px;
    padding: 9px 13px 7px 13px;
    max-width: 78%;
    font-size: 13.5px;
    line-height: 1.42;
    box-shadow: 0 1px 2px rgba(0,0,0,0.35);
}
.wa-sender {
    font-size: 11px;
    font-weight: 600;
    margin-bottom: 3px;
}
.wa-time {
    font-size: 10.5px;
    color: #99AAB5;
    text-align: right;
    margin-top: 4px;
}
.wa-ticks {
    color: #53BDEB;
    margin-left: 3px;
}

/* Botones */
.stButton > button {
    border-radius: 8px !important;
    font-size: 13px !important;
    font-weight: 500 !important;
}
.stButton > button[kind="primary"] {
    background-color: #1D9E75 !important;
    border: 1px solid #1D9E75 !important;
    color: #ffffff !important;
}
.stButton > button[kind="primary"]:hover {
    background-color: #178562 !important;
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 2. Utilidades de formato y estado
# ---------------------------------------------------------------------------
def fmt_int(n: int | float) -> str:
    return f"{int(round(n)):,}".replace(",", " ")


def fmt_soles(n: Any) -> str:
    try:
        if n is None or pd.isna(n):
            return "—"
        return f"S/ {int(round(float(n))):,}".replace(",", " ")
    except Exception:
        return "—"


def fmt_pct(n: Any, is_decimal: bool = False) -> str:
    try:
        if n is None or pd.isna(n):
            return "—"
        val = float(n) * 100.0 if is_decimal else float(n)
        return f"{val:.1f}%"
    except Exception:
        return "—"


def get_gemini_api_key() -> str:
    try:
        if "GEMINI_API_KEY" in st.secrets:
            val = str(st.secrets["GEMINI_API_KEY"]).strip()
            if val:
                return val
    except Exception:
        pass
    env_val = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_val:
        return env_val
    # Respaldo directo al secrets.toml del repositorio (funciona sin importar desde qué carpeta se ejecute streamlit)
    local_secrets = ROOT_DIR / ".streamlit" / "secrets.toml"
    if local_secrets.exists():
        try:
            data = tomllib.loads(local_secrets.read_text(encoding="utf-8"))
            val = str(data.get("GEMINI_API_KEY", "")).strip()
            if val:
                return val
        except Exception:
            pass
    return ""


def _clean_html(raw: str) -> str:
    """Elimina sangrías y líneas vacías para que Markdown nunca convierta bloques HTML en código."""
    return "".join(line.strip() for line in raw.splitlines() if line.strip())


def _data_fingerprint(df: pd.DataFrame) -> str:
    h = hashlib.md5()
    h.update(f"{len(df)}_{float(df['PROBABILIDAD'].mean()):.6f}_{int(df['PASA_FILTRO_RIESGO'].sum())}".encode())
    return h.hexdigest()[:12]


def _hora_actual() -> str:
    return datetime.now().strftime("%H:%M")


def init_state(df_scores: pd.DataFrame, api_key: str, model_name: str = "gemini-3.5-flash-lite") -> None:
    """Inicializa el plan IA y el estado de Gerente → Asesor → Cierre → WhatsApp."""
    fp = _data_fingerprint(df_scores)
    current_plan = st.session_state.get("plan_ia")
    was_fallback = isinstance(current_plan, dict) and "Respaldo" in str(current_plan.get("origen_analisis", ""))

    # Si ya tenemos plan para esta base (y no acaba de llegar una API key para reemplazar un respaldo), conservar estado
    if st.session_state.get("data_fp") == fp and current_plan and not (was_fallback and bool(api_key)):
        return

    persisted = cargar_estado_guardado()
    saved_plan = persisted.get("plan_ia") if persisted.get("data_fp") == fp else None
    saved_is_fallback = isinstance(saved_plan, dict) and "Respaldo" in str(saved_plan.get("origen_analisis", ""))

    if (
        saved_plan
        and isinstance(saved_plan.get("campanas"), list)
        and len(saved_plan["campanas"]) == 4
        and not (saved_is_fallback and bool(api_key))
    ):
        plan_ia = saved_plan
        aprobadas = persisted.get("aprobadas", {})
        textos_custom = persisted.get("textos", {})
        canales_custom = persisted.get("canales", {})
    else:
        with st.spinner("Analizando la cartera del mes con Gemini 3.5 Flash para identificar 4 perfiles y acciones…"):
            plan_ia = descubrir_plan_campanas_ia(df_scores, api_key=api_key, model_name=model_name)
        aprobadas = {}
        textos_custom = {}
        canales_custom = {}
        guardar_estado_local(
            {
                "data_fp": fp,
                "plan_ia": plan_ia,
                "aprobadas": {},
                "textos": {},
                "canales": {},
            }
        )

    st.session_state["data_fp"] = fp
    st.session_state["plan_ia"] = plan_ia
    st.session_state["aprobadas"] = aprobadas
    st.session_state["textos_custom"] = textos_custom
    st.session_state["canales_custom"] = canales_custom
    st.session_state["editando_campana"] = None

    # Estado del flujo del Asesor
    st.session_state["campanas_enviadas"] = set()      # nombres de campañas despachadas masivamente
    st.session_state["envios_individuales"] = {}       # {ID_REGISTRO: {"campana", "canal", "fecha"}}
    st.session_state["leads_seed"] = 42
    st.session_state["leads_df"] = pd.DataFrame()
    st.session_state["leads_embudo"] = {"enviados": 0, "abrieron": 0, "leads_calientes_total": 0}
    st.session_state["estados_cierre"] = {}            # {ID_REGISTRO: "Respondió interesado" | "En chat WhatsApp" | "Desembolsó"}
    st.session_state["wa_chats"] = {}                  # {ID_REGISTRO: [{"rol": "asesor"|"cliente", "texto": ..., "hora": ...}]}
    st.session_state["wa_interes"] = {}                # {ID_REGISTRO: "explorando" | "interesado" | "listo_para_cerrar"}
    st.session_state["lead_wa_id"] = None


def persist_gerente_state() -> None:
    guardar_estado_local(
        {
            "data_fp": st.session_state.get("data_fp", ""),
            "plan_ia": st.session_state.get("plan_ia", {}),
            "aprobadas": st.session_state.get("aprobadas", {}),
            "textos": st.session_state.get("textos_custom", {}),
            "canales": st.session_state.get("canales_custom", {}),
        }
    )


def get_mensaje_final(camp_info: dict[str, Any]) -> str:
    return st.session_state.get("textos_custom", {}).get(camp_info["nombre"], camp_info["mensaje"])


def get_canal_final(camp_info: dict[str, Any]) -> str:
    return st.session_state.get("canales_custom", {}).get(camp_info["nombre"], camp_info["canal"])


def obtener_df_enviados(df_asig: pd.DataFrame) -> pd.DataFrame:
    """Retorna todos los clientes a los que el Asesor ya les envió mensaje (masivo o individual)."""
    camps_env = st.session_state.get("campanas_enviadas", set())
    indiv_ids = set(st.session_state.get("envios_individuales", {}).keys())
    if not camps_env and not indiv_ids:
        return df_asig.iloc[0:0].copy()
    mask = df_asig["CAMPANA"].isin(camps_env) | df_asig["ID_REGISTRO"].isin(indiv_ids)
    return df_asig.loc[mask].copy()


# ---------------------------------------------------------------------------
# 3. Aplicar navegación pendiente (evita mutar keys de widgets ya instanciados)
# ---------------------------------------------------------------------------
ROL_GERENTE = "👔 Gerente"
ROL_ASESOR = "💼 Asesor comercial"

SUB_ENVIOS = "📤 Envío de mensajes"
SUB_CIERRE = "🔥 Cierre · Leads calientes"
SUB_WHATSAPP = "💬 Simulación WhatsApp"

if "_pending_rol" in st.session_state:
    st.session_state["nav_rol"] = st.session_state.pop("_pending_rol")
if "_pending_sub" in st.session_state:
    st.session_state["nav_sub_asesor"] = st.session_state.pop("_pending_sub")
if "_pending_wa_input" in st.session_state:
    st.session_state["wa_input_text"] = st.session_state.pop("_pending_wa_input")

if "nav_rol" not in st.session_state:
    st.session_state["nav_rol"] = ROL_GERENTE
if "nav_sub_asesor" not in st.session_state:
    st.session_state["nav_sub_asesor"] = SUB_ENVIOS


# ---------------------------------------------------------------------------
# 4. Barra lateral: carga de base + configuración de IA + avance del flujo
# ---------------------------------------------------------------------------
secret_api_key = get_gemini_api_key()

MODEL_OPTIONS = {
    "Gemini 3.5 Flash Lite (recomendado)": "gemini-3.5-flash-lite",
    "Gemini 3.5 Flash": "gemini-3.5-flash",
}

with st.sidebar:
    st.markdown("### 📣 CrediPulse IA")
    st.caption("Motor comercial predictivo + Agente IA")

    uploaded = st.file_uploader(
        "Base de clientes (.parquet o .csv)",
        type=["parquet", "csv"],
        help="Sube tu cartera puntuada (scores_sep.parquet). En local se carga automáticamente si existe en disco.",
    )
    if uploaded is not None:
        scores_raw = leer_archivo_subido(uploaded)
        origen_datos = f"Archivo: {uploaded.name} ({fmt_int(len(scores_raw))} clientes)"
    else:
        scores_raw, origen_datos = cargar_scores_local()

    if scores_raw is not None:
        st.caption(f"Base activa: **{origen_datos}**")

    st.divider()
    st.markdown("#### ✨ Motor de IA")
    model_label = st.selectbox(
        "Modelo seleccionado",
        options=list(MODEL_OPTIONS.keys()),
        index=0,
        key="sidebar_model_label",
    )
    selected_model = MODEL_OPTIONS[model_label]

    user_api_key = st.text_input(
        "API Key de Gemini",
        type="password",
        placeholder="Pega tu API key aquí" if not secret_api_key else "Detectada desde Secrets (opcional sobrescribir)",
        help="Tu clave solo vive en esta sesión y nunca se guarda en el repositorio.",
        key="sidebar_api_key",
    ).strip()
    api_key = user_api_key or secret_api_key

    short_mdl = "Gemini 3.5 Flash Lite" if selected_model == "gemini-3.5-flash-lite" else "Gemini 3.5 Flash"
    if api_key:
        st.success(f"Activo: {short_mdl}", icon="✨")
    else:
        st.info(f"Pega tu API key de Gemini arriba para activar {short_mdl} en vivo (sin clave corre en modo respaldo).")

    st.divider()


if scores_raw is None:
    st.markdown(
        _clean_html(
            """
            <div class="top-header">
                <div class="top-header-left">
                    <span>📣</span>
                    <span>CrediPulse IA · Gestión de Campañas Personalizadas</span>
                </div>
                <div class="top-header-right">Esperando cartera de clientes</div>
            </div>
            <div class="hero-title">Campañas personalizadas impulsadas por IA</div>
            <div class="hero-subtitle">Convierte las probabilidades del modelo predictivo en decisiones de Gerencia, envíos del Asesor y cierres por WhatsApp.</div>
            <div class="ia-brief-box">
                <div class="ia-brief-tag">📂 Paso 1 · Carga tu base de clientes</div>
                <p class="ia-brief-text" style="margin-bottom:10px;">
                    Por privacidad y reglas de la competencia, los datos de clientes no se almacenan en el repositorio público.
                    Para iniciar la demo en vivo:
                </p>
                <ul style="margin:0;padding-left:20px;font-size:13.8px;color:#dfe6ee;line-height:1.6;">
                    <li style="margin-bottom:6px;"><strong style="color:#fff;">1. Sube la base puntuada</strong> (<code>scores_sep.parquet</code>) en el panel izquierdo.</li>
                    <li style="margin-bottom:6px;"><strong style="color:#fff;">2. Ingresa tu API Key de Gemini</strong> en el panel izquierdo (si no está en Streamlit Secrets) para activar <strong>Gemini 3.5 Flash Lite</strong> en vivo.</li>
                    <li><strong style="color:#fff;">3. Recorre el flujo completo:</strong> 👔 Gerente aprueba las 4 campañas → 💼 Asesor envía mensajes → 🔥 Cierre genera Leads calientes → 💬 Simulador WhatsApp negocia en vivo.</li>
                </ul>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
    st.stop()

init_state(scores_raw, api_key, model_name=selected_model)
df_asig, resumen = aplicar_plan_campanas(scores_raw, st.session_state["plan_ia"])

# Calcular métricas transversales para sidebar y encabezados
camps_orden = resumen["orden"]
aprobadas_dict = st.session_state.get("aprobadas", {})
camps_aprobadas = [c for c in camps_orden if aprobadas_dict.get(c, False)]
df_enviados = obtener_df_enviados(df_asig)
n_enviados = len(df_enviados)
leads_df = st.session_state.get("leads_df", pd.DataFrame())
n_leads_cola = len(leads_df)
n_cierres = sum(1 for v in st.session_state.get("estados_cierre", {}).values() if v == "Desembolsó")

with st.sidebar:
    st.markdown("#### Avance del flujo")
    st.markdown(
        f"1. **Gerente:** `{len(camps_aprobadas)} / 4` aprobadas\n"
        f"2. **Envíos:** `{fmt_int(n_enviados)}` mensajes\n"
        f"3. **Leads calientes:** `{fmt_int(n_leads_cola)}` en cola\n"
        f"4. **Desembolsos:** `{fmt_int(n_cierres)}` cerrados"
    )
    st.divider()
    if st.button("↺ Reiniciar demo completa", width="stretch"):
        limpiar_estado_local()
        for k in [
            "data_fp", "plan_ia", "aprobadas", "textos_custom", "canales_custom",
            "editando_campana", "campanas_enviadas", "envios_individuales",
            "leads_df", "leads_embudo", "estados_cierre", "wa_chats", "wa_interes", "lead_wa_id",
        ]:
            st.session_state.pop(k, None)
        st.session_state["_pending_rol"] = ROL_GERENTE
        st.session_state["_pending_sub"] = SUB_ENVIOS
        st.rerun()


# ---------------------------------------------------------------------------
# 5. Encabezado global y selector de Rol (Gerente vs Asesor comercial)
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="top-header">
        <div class="top-header-left">
            <span>📣</span>
            <span>CrediPulse IA · Gestión de Campañas Personalizadas</span>
        </div>
        <div class="top-header-right">Cartera real del mes · {fmt_int(len(df_asig))} clientes evaluados</div>
    </div>
    """,
    unsafe_allow_html=True,
)

nav_col, info_col = st.columns([1.2, 1.8])
with nav_col:
    rol_activo = st.segmented_control(
        "Rol activo",
        options=[ROL_GERENTE, ROL_ASESOR],
        key="nav_rol",
        label_visibility="collapsed",
        width="stretch",
    )
    if rol_activo is None:
        rol_activo = ROL_GERENTE
with info_col:
    if rol_activo == ROL_GERENTE:
        st.caption("Vista estratégica: revisa los 4 perfiles descubiertos por la IA y decide qué campañas aprobar para el equipo comercial.")
    else:
        st.caption("Vista operativa: recibe las campañas aprobadas por Gerencia, envía mensajes a clientes y gestiona el cierre con Leads calientes.")


# ---------------------------------------------------------------------------
# 6. DIÁLOGO DE EDICIÓN (Gerente)
# ---------------------------------------------------------------------------
@st.dialog("Editar campaña antes de aprobar", width="large")
def dialogo_editar_campana(camp_info: dict[str, Any]) -> None:
    nombre = camp_info["nombre"]
    canal_actual = get_canal_final(camp_info)
    msg_actual = get_mensaje_final(camp_info)
    max_chars = 300 if canal_actual == "WhatsApp" else 160

    st.markdown(f"**{nombre}** · {fmt_int(camp_info['clientes'])} clientes · ~{fmt_int(camp_info['creditos_esperados'])} créditos esperados")
    st.caption(f"Regla IA: {camp_info['regla_texto']} — {camp_info['patron_detectado']}")

    nuevo_canal = st.radio(
        "Canal sugerido",
        options=["WhatsApp", "Push app"],
        index=0 if canal_actual == "WhatsApp" else 1,
        horizontal=True,
        key=f"dlg_canal_{nombre}",
    )

    draft_key = f"draft_msg_{nombre}"
    if draft_key not in st.session_state:
        st.session_state[draft_key] = msg_actual

    nuevo_texto = st.text_area(
        "Mensaje digital al cliente",
        key=draft_key,
        height=110,
        max_chars=max_chars,
        help=f"Límite recomendado para {nuevo_canal}: {max_chars} caracteres.",
    )
    st.caption(f"Longitud: {len(nuevo_texto)} / {max_chars} caracteres")

    with st.container(border=True):
        st.markdown("**✨ Pedir ajuste al agente IA**")
        c_in, c_btn = st.columns([3.2, 1.1])
        with c_in:
            pedido = st.text_input(
                "Instrucción",
                placeholder="Ej: hazlo más cercano, más corto o resalta la tasa preferencial",
                label_visibility="collapsed",
                key=f"dlg_ia_in_{nombre}",
            )
        with c_btn:
            if st.button("✨ Reescribir", width="stretch", key=f"dlg_ia_btn_{nombre}"):
                if pedido.strip():
                    with st.spinner("Reescribiendo con Gemini…"):
                        sug, info_msg = refinar_mensaje_con_ia(camp_info, nuevo_texto, pedido, api_key, model_name=selected_model)
                    if sug:
                        st.session_state[draft_key] = sug
                        st.success(info_msg)
                        st.rerun()
                    else:
                        st.warning(info_msg)

    c_save, c_app, c_cancel = st.columns([1.2, 1.4, 0.9])
    with c_save:
        if st.button("Guardar borrador", width="stretch"):
            st.session_state["textos_custom"][nombre] = nuevo_texto.strip()
            st.session_state["canales_custom"][nombre] = nuevo_canal
            persist_gerente_state()
            st.session_state["editando_campana"] = None
            st.session_state.pop(draft_key, None)
            st.rerun()
    with c_app:
        if st.button("✓ Guardar y aprobar campaña", type="primary", width="stretch"):
            st.session_state["textos_custom"][nombre] = nuevo_texto.strip()
            st.session_state["canales_custom"][nombre] = nuevo_canal
            st.session_state["aprobadas"][nombre] = True
            persist_gerente_state()
            st.session_state["editando_campana"] = None
            st.session_state.pop(draft_key, None)
            st.rerun()
    with c_cancel:
        if st.button("Cancelar", width="stretch"):
            st.session_state["editando_campana"] = None
            st.session_state.pop(draft_key, None)
            st.rerun()


# ===========================================================================
# VISTA 1: 👔 GERENTE — CAMPAÑAS PERSONALIZADAS
# ===========================================================================
if rol_activo == ROL_GERENTE:
    h_left, h_right = st.columns([3.5, 1.1])
    with h_left:
        st.markdown('<div class="hero-title">Campañas personalizadas</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="hero-subtitle">Aprobación gerencial · El agente IA analiza los datos del mes, detecta 4 perfiles específicos y propone 4 acciones fundamentadas.</div>',
            unsafe_allow_html=True,
        )
    with h_right:
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        if st.button("↻ Re-analizar mes con IA", width="stretch"):
            with st.spinner(f"Consultando a {short_mdl} sobre la cartera del mes…"):
                nuevo_plan = descubrir_plan_campanas_ia(scores_raw, api_key=api_key, model_name=selected_model)
            st.session_state["plan_ia"] = nuevo_plan
            st.session_state["aprobadas"] = {}
            st.session_state["textos_custom"] = {}
            st.session_state["canales_custom"] = {}
            st.session_state["campanas_enviadas"] = set()
            st.session_state["envios_individuales"] = {}
            st.session_state["leads_df"] = pd.DataFrame()
            st.session_state["estados_cierre"] = {}
            st.session_state["wa_chats"] = {}
            persist_gerente_state()
            st.rerun()

    # Informe IA en viñetas súper claras para el Gerente
    origen_ia_tag = html.escape(resumen.get("origen_analisis", "Análisis IA (Gemini 3.5 Flash Lite)"))
    intro_txt = (
        resumen.get("resumen_intro")
        or f"Al revisar los {fmt_int(len(df_asig))} clientes de este mes, detecté 4 grupos claros con buena oportunidad de sacar crédito y una acción recomendada para cada uno:"
    )
    vinetas = resumen.get("resumen_vinetas") or []
    if len(vinetas) < 4:
        # Fallback limpio en viñetas a partir de las 4 campañas descubiertas
        vinetas = [
            f"{c['nombre']} ({fmt_int(c['clientes'])} clientes · {get_canal_final(c)}): {c['patron_detectado']} → {c['decision']}"
            for c in resumen["campanas"]
        ]
    cierre_txt = (
        f"Protección automática: dejamos fuera a {fmt_int(resumen['excluidos_riesgo'])} clientes con atrasos "
        f"y a {fmt_int(resumen['excluidos_baja'])} con muy baja probabilidad para no gastar envíos ni incomodarlos."
    )

    items_li = []
    for v in vinetas:
        if ":" in v:
            head, body = v.split(":", 1)
            items_li.append(
                f"<li style='margin-bottom:6px;'><strong style='color:#ffffff;'>{html.escape(head.strip())}:</strong> {html.escape(body.strip())}</li>"
            )
        else:
            items_li.append(f"<li style='margin-bottom:6px;'>{html.escape(v)}</li>")

    brief_html = _clean_html(
        f"""
        <div class="ia-brief-box">
            <div class="ia-brief-tag">✨ Resumen ejecutivo · {origen_ia_tag}</div>
            <p class="ia-brief-text" style="margin-bottom:10px;font-weight:500;">{html.escape(intro_txt)}</p>
            <ul style="margin:0 0 10px 0;padding-left:20px;font-size:13.8px;color:#dfe6ee;line-height:1.55;">
                {''.join(items_li)}
            </ul>
            <p class="ia-brief-text" style="font-size:13px;color:#9ce6cd;margin-top:4px;">🛡️ {html.escape(cierre_txt)}</p>
        </div>
        """
    )
    st.markdown(brief_html, unsafe_allow_html=True)

    # 4 KPIs gerenciales
    k1, k2, k3, k4 = st.columns(4)
    kpis_ger = [
        ("Clientes en las 4 campañas", fmt_int(resumen["clientes_en_campanas"]), "#ffffff"),
        ("Créditos esperados", f"~{fmt_int(resumen['creditos_esperados'])}", "#ffffff"),
        (
            "Campañas aprobadas",
            f"{len(camps_aprobadas)} / 4",
            "#5DCAA5" if len(camps_aprobadas) > 0 else "#EF9F27",
        ),
        (
            "Excluidos (riesgo + baja prob.)",
            fmt_int(resumen["excluidos_riesgo"] + resumen["excluidos_baja"]),
            "#9ca3af",
        ),
    ]
    for col, (lbl, val, color) in zip([k1, k2, k3, k4], kpis_ger):
        with col:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">{lbl}</div>'
                f'<div class="kpi-value" style="color:{color};">{val}</div></div>',
                unsafe_allow_html=True,
            )

    if len(camps_aprobadas) > 0:
        b_col1, b_col2 = st.columns([3.5, 1.2])
        with b_col1:
            st.markdown(
                f'<div class="flow-banner">✓ <strong>{len(camps_aprobadas)} campaña(s) aprobada(s)</strong> '
                f'habilitada(s) para el equipo comercial. El envío de mensajes y el cierre con Leads calientes '
                f'se gestionan en la pestaña <strong>💼 Asesor comercial</strong>.</div>',
                unsafe_allow_html=True,
            )
        with b_col2:
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            if st.button("Ir a 💼 Asesor comercial →", type="primary", width="stretch"):
                st.session_state["_pending_rol"] = ROL_ASESOR
                st.session_state["_pending_sub"] = SUB_ENVIOS
                st.rerun()

    st.markdown(
        '<div class="section-title"><span>✨</span><span>4 perfiles detectados y acciones sugeridas (decisión de Gerencia)</span></div>',
        unsafe_allow_html=True,
    )

    # Cuadrícula 2×2 de campañas
    for row_idx in range(2):
        c_left, c_right = st.columns(2)
        for col_idx, container_col in enumerate([c_left, c_right]):
            idx = row_idx * 2 + col_idx
            if idx >= len(resumen["campanas"]):
                continue
            c = resumen["campanas"][idx]
            nombre = c["nombre"]
            aprobada = bool(aprobadas_dict.get(nombre, False))
            canal = get_canal_final(c)
            mensaje = get_mensaje_final(c)
            canal_ico = "💬" if canal == "WhatsApp" else "📱"

            with container_col:
                with st.container(border=True):
                    marker_cls = "camp-card-marker camp-card-approved" if aprobada else "camp-card-marker"
                    st.markdown(
                        f"""
                        <div class="{marker_cls}">
                            <div class="camp-header">
                                <div class="camp-name">{idx + 1}. {html.escape(nombre)}</div>
                                <span class="camp-pill" style="background:{c['pill_bg']};color:{c['pill_color']};">{html.escape(c['segmento'])}</span>
                            </div>
                            <div class="camp-meta">
                                <span>👥 <strong>{fmt_int(c['clientes'])}</strong> clientes</span>
                                <span>🎯 ~{fmt_int(c['creditos_esperados'])} créditos esperados ({c['prob_promedio']*100:.1f}%)</span>
                                <span>{canal_ico} {html.escape(canal)}</span>
                            </div>
                            <div class="camp-rule-chip">🔎 Corte IA: {html.escape(c['regla_texto'])}</div>
                            <div class="camp-patron"><strong>Perfil:</strong> {html.escape(c['patron_detectado'])}</div>
                            <div class="camp-decision"><strong>Acción y fundamento:</strong> {html.escape(c['decision'])}</div>
                            <div class="camp-quote">"{html.escape(mensaje)}"</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    if aprobada:
                        a1, a2, a3 = st.columns([1.8, 0.95, 0.95])
                        with a1:
                            st.markdown('<div class="camp-status-ok">✓ Aprobada para Asesores</div>', unsafe_allow_html=True)
                        with a2:
                            if st.button("✎ Editar", key=f"ger_edit_{idx}", width="stretch"):
                                st.session_state["editando_campana"] = nombre
                                st.rerun()
                        with a3:
                            if st.button("✕ Revocar", key=f"ger_rev_{idx}", width="stretch"):
                                st.session_state["aprobadas"][nombre] = False
                                st.session_state["campanas_enviadas"].discard(nombre)
                                persist_gerente_state()
                                st.rerun()
                    else:
                        b1, b2 = st.columns([1.3, 1.0])
                        with b1:
                            if st.button("✓ Aprobar campaña", type="primary", key=f"ger_app_{idx}", width="stretch"):
                                st.session_state["aprobadas"][nombre] = True
                                persist_gerente_state()
                                st.rerun()
                        with b2:
                            if st.button("✎ Editar", key=f"ger_edit_{idx}", width="stretch"):
                                st.session_state["editando_campana"] = nombre
                                st.rerun()

    # Abrir diálogo de edición si aplica
    if st.session_state.get("editando_campana") in resumen["by_name"]:
        dialogo_editar_campana(resumen["by_name"][st.session_state["editando_campana"]])

    # Barra de exclusiones + respaldo técnico colapsado
    umbral_pct = resumen["umbral_baja_prob"] * 100.0
    st.markdown(
        f"""
        <div class="excl-bar">
            <span>🛡️</span>
            <div>
                <strong>Protección de cartera:</strong>
                <strong>{fmt_int(resumen['excluidos_baja'])}</strong> clientes excluidos por baja probabilidad (&lt; {umbral_pct:.1f}%) para no saturarlos, y
                <strong>{fmt_int(resumen['excluidos_riesgo'])}</strong> excluidos por filtro de riesgo crediticio (atrasos o calificación RCC no normal).
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("📊 Respaldo del modelo predictivo: por qué supera las reglas tradicionales (AUC 0.7274)", expanded=False):
        st.markdown(
            """
            **¿Por qué este modelo es mejor que las formas habituales de elegir a quién ofrecer un crédito?**

            En muchos bancos todavía se eligen clientes por reglas simples (por ejemplo, *"contactar a los que ya pagaron gran parte de su crédito"* o *"a los que usan mucho su tarjeta"*). Al probar nuestro modelo sobre **204 205 casos reales**, los resultados son claros:
            - **Más del doble de efectivo que elegir al azar:** si contactamos solo al **20% de clientes** con mayor puntaje del modelo, capturamos el **42.0%** de todos los créditos del mes (casi **4 de cada 10** terminan tomando crédito), frente a apenas **22.8%** con la regla tradicional de avance de cuotas y **20.0%** al azar.
            - **Ahorra presupuesto y evita molestar clientes:** el modelo concentra la acción comercial en los grupos con **46.4%** de tasa real (decil más alto) y deja en paz al decil más bajo, donde solo **3.7%** toma crédito (**12.4 veces menos**).
            - **Control y transparencia (uso responsable):** la IA ayuda a interpretar patrones y redactar las propuestas, pero **todos los números** (clientes, probabilidades y créditos esperados) salen directamente de los datos reales del banco. La IA nunca inventa cifras y **ningún mensaje sale sin que el gerente apruebe primero la campaña**.
            """
        )

        oof_gain_path = ARTIFACTS_DIR / "oof_gain_curve.parquet"
        oof_dec_path = ARTIFACTS_DIR / "oof_deciles.parquet"
        g_col1, g_col2 = st.columns(2)

        with g_col1:
            if oof_gain_path.exists():
                gdf = pd.read_parquet(oof_gain_path).sort_values("pct_contactado")
                x_pct = gdf["pct_contactado"] * 100.0
                fig_gain = go.Figure()
                fig_gain.add_trace(
                    go.Scatter(
                        x=x_pct,
                        y=gdf["cap_modelo2"] * 100.0,
                        name="Nuestro modelo predictivo",
                        line=dict(color="#5DCAA5", width=3),
                        hovertemplate="Top %{x:.0f}% clientes → %{y:.1f}% créditos<extra>Nuestro modelo</extra>",
                    )
                )
                fig_gain.add_trace(
                    go.Scatter(
                        x=x_pct,
                        y=gdf["cap_regla_tarjeta"] * 100.0,
                        name="Regla típica: uso de tarjeta",
                        line=dict(color="#60A5FA", width=2, dash="dot"),
                        hovertemplate="Top %{x:.0f}% → %{y:.1f}%<extra>Regla tarjeta</extra>",
                    )
                )
                fig_gain.add_trace(
                    go.Scatter(
                        x=x_pct,
                        y=gdf["cap_regla_avance"] * 100.0,
                        name="Regla clásica: avance de cuotas",
                        line=dict(color="#EF9F27", width=2, dash="dash"),
                        hovertemplate="Top %{x:.0f}% → %{y:.1f}%<extra>Regla avance</extra>",
                    )
                )
                fig_gain.add_trace(
                    go.Scatter(
                        x=x_pct,
                        y=gdf["cap_azar"] * 100.0,
                        name="Elegir al azar",
                        line=dict(color="#6B7280", width=1.5, dash="dashdot"),
                        hovertemplate="Top %{x:.0f}% → %{y:.1f}%<extra>Azar</extra>",
                    )
                )
                fig_gain.add_vline(x=20, line_width=1, line_dash="dot", line_color="#9ca3af")
                fig_gain.add_annotation(
                    x=20,
                    y=42.0,
                    text="Top 20%: 42.0% capturado<br>(vs 22.8% regla clásica)",
                    showarrow=True,
                    arrowhead=2,
                    ax=55,
                    ay=-35,
                    font=dict(size=11, color="#d1fae5"),
                    bgcolor="#14362c",
                    bordercolor="#5DCAA5",
                )
                fig_gain.update_layout(
                    title=dict(text="Curva de eficiencia: créditos capturados según % contactado", font=dict(size=13, color="#f3f4f6")),
                    xaxis=dict(title="% de clientes contactados (ordenados por puntaje)", gridcolor="#2a2e36", ticksuffix="%"),
                    yaxis=dict(title="% de créditos del mes capturados", gridcolor="#2a2e36", ticksuffix="%"),
                    paper_bgcolor="#1b1e23",
                    plot_bgcolor="#1b1e23",
                    font=dict(color="#d1d5db", size=11),
                    legend=dict(orientation="h", yanchor="bottom", y=-0.34, xanchor="center", x=0.5, font=dict(size=10.5)),
                    margin=dict(l=45, r=18, t=42, b=78),
                    height=355,
                )
                st.plotly_chart(fig_gain, width="stretch")

        with g_col2:
            if oof_dec_path.exists():
                ddf = pd.read_parquet(oof_dec_path).sort_values("decil", ascending=False)
                labels_d = [f"D{int(d)}" for d in ddf["decil"]]
                fig_dec = go.Figure()
                fig_dec.add_trace(
                    go.Bar(
                        x=labels_d,
                        y=ddf["tasa_real"] * 100.0,
                        name="Tasa real de desembolso",
                        marker_color=["#5DCAA5" if i < 3 else "#374151" for i in range(len(ddf))],
                        text=[f"{v*100:.1f}%" for v in ddf["tasa_real"]],
                        textposition="outside",
                        textfont=dict(size=10, color="#e5e7eb"),
                        hovertemplate="Decil %{x}: %{y:.1f}% real<extra></extra>",
                    )
                )
                fig_dec.add_trace(
                    go.Scatter(
                        x=labels_d,
                        y=ddf["prob_modelo2"] * 100.0,
                        name="Probabilidad predicha",
                        mode="lines+markers",
                        line=dict(color="#EF9F27", width=2.2),
                        marker=dict(size=6),
                        hovertemplate="Decil %{x}: %{y:.1f}% predicho<extra></extra>",
                    )
                )
                fig_dec.update_layout(
                    title=dict(text="Separación y calibración: tasa real vs predicha por decil (D10 = más alto)", font=dict(size=13, color="#f3f4f6")),
                    xaxis=dict(title="Deciles de puntaje (D10 = mayor propensión → D1 = menor)", gridcolor="#2a2e36"),
                    yaxis=dict(title="% de clientes que toman crédito", gridcolor="#2a2e36", ticksuffix="%", range=[0, 56]),
                    paper_bgcolor="#1b1e23",
                    plot_bgcolor="#1b1e23",
                    font=dict(color="#d1d5db", size=11),
                    legend=dict(orientation="h", yanchor="bottom", y=-0.34, xanchor="center", x=0.5, font=dict(size=10.5)),
                    margin=dict(l=45, r=18, t=42, b=78),
                    height=355,
                )
                st.plotly_chart(fig_dec, width="stretch")


# ===========================================================================
# VISTA 2: 💼 ASESOR COMERCIAL — ENVÍOS, CIERRE Y SIMULACIÓN WHATSAPP
# ===========================================================================
else:
    st.markdown('<div class="hero-title">Consola del Asesor Comercial</div>', unsafe_allow_html=True)

    if not camps_aprobadas:
        st.markdown(
            """
            <div class="ia-brief-box" style="border-color:#5a4320;background:#231f18;">
                <div class="ia-brief-tag" style="color:#EF9F27;background:#3a2c12;border-color:#694d1e;">⏳ Esperando aprobación de Gerencia</div>
                <p class="ia-brief-text">
                    Aún no hay campañas aprobadas por el Gerente. En este flujo, Gerencia define y aprueba qué campañas se activan,
                    y el Asesor Comercial ejecuta los envíos, ubica a los clientes impactados y cierra los Leads calientes.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("← Ir a 👔 Gerente para aprobar campañas", type="primary"):
            st.session_state["_pending_rol"] = ROL_GERENTE
            st.rerun()
        st.stop()

    # Sub-menú del Asesor: 3 pestañas claras al lado
    sub_asesor = st.segmented_control(
        "Módulo del asesor",
        options=[SUB_ENVIOS, SUB_CIERRE, SUB_WHATSAPP],
        key="nav_sub_asesor",
        label_visibility="collapsed",
        width="stretch",
    )
    if sub_asesor is None:
        sub_asesor = SUB_ENVIOS

    df_aprobados_pool = df_asig[df_asig["CAMPANA"].isin(camps_aprobadas)].copy()

    # -----------------------------------------------------------------------
    # SUB-MENÚ 2A: 📤 ENVÍO DE MENSAJES
    # -----------------------------------------------------------------------
    if sub_asesor == SUB_ENVIOS:
        n_total_impactados = len(df_aprobados_pool)
        n_pendientes = max(0, n_total_impactados - n_enviados)

        k1, k2, k3, k4 = st.columns(4)
        for col, (lbl, val, color) in zip(
            [k1, k2, k3, k4],
            [
                ("Campañas aprobadas por Gerencia", str(len(camps_aprobadas)), "#5DCAA5"),
                ("Clientes impactados", fmt_int(n_total_impactados), "#ffffff"),
                ("Mensajes enviados", fmt_int(n_enviados), "#5DCAA5" if n_enviados > 0 else "#ffffff"),
                ("Pendientes por enviar", fmt_int(n_pendientes), "#EF9F27" if n_pendientes > 0 else "#9ca3af"),
            ],
        ):
            with col:
                st.markdown(
                    f'<div class="kpi-card"><div class="kpi-label">{lbl}</div>'
                    f'<div class="kpi-value" style="color:{color};">{val}</div></div>',
                    unsafe_allow_html=True,
                )

        # Barra de envío rápido en bloque
        top_s1, top_s2 = st.columns([2.8, 1.3])
        with top_s1:
            st.markdown(
                '<div class="section-title"><span>📤</span><span>Campañas aprobadas listas para enviar</span></div>',
                unsafe_allow_html=True,
            )
        with top_s2:
            st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
            faltan_masivo = [c for c in camps_aprobadas if c not in st.session_state["campanas_enviadas"]]
            if faltan_masivo:
                if st.button(f"🚀 Enviar todas ({len(faltan_masivo)})", type="primary", width="stretch"):
                    for cn in faltan_masivo:
                        st.session_state["campanas_enviadas"].add(cn)
                    st.rerun()
            else:
                if st.button("🔥 Ir a Cierre · Leads calientes →", type="primary", width="stretch"):
                    st.session_state["_pending_sub"] = SUB_CIERRE
                    st.rerun()

        # Tarjetas de cada campaña aprobada por el gerente
        for c_name in camps_aprobadas:
            c_info = resumen["by_name"][c_name]
            canal_c = get_canal_final(c_info)
            msg_c = get_mensaje_final(c_info)
            ya_enviada = c_name in st.session_state["campanas_enviadas"]
            canal_ico = "💬" if canal_c == "WhatsApp" else "📱"

            with st.container(border=True):
                rc1, rc2, rc3 = st.columns([2.4, 1.1, 1.1])
                with rc1:
                    st.markdown(
                        f"**{c_name}** &nbsp; "
                        f"<span class='camp-pill' style='background:{c_info['pill_bg']};color:{c_info['pill_color']};'>{html.escape(c_info['segmento'])}</span>",
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        f"👥 {fmt_int(c_info['clientes'])} clientes afectados · "
                        f"🎯 ~{fmt_int(c_info['creditos_esperados'])} créditos esperados · "
                        f"🔎 {c_info['regla_texto']}"
                    )
                    st.markdown(f"<div class='camp-quote' style='min-height:auto;margin-bottom:0;'>\"{html.escape(msg_c)}\"</div>", unsafe_allow_html=True)
                with rc2:
                    canal_sel = st.selectbox(
                        "Canal de envío",
                        options=["WhatsApp", "Push app"],
                        index=0 if canal_c == "WhatsApp" else 1,
                        key=f"asesor_canal_{c_name}",
                        disabled=ya_enviada,
                    )
                    if canal_sel != canal_c and not ya_enviada:
                        st.session_state["canales_custom"][c_name] = canal_sel
                with rc3:
                    st.markdown("<div style='height:22px'></div>", unsafe_allow_html=True)
                    if ya_enviada:
                        st.success(f"✓ Enviada ({canal_ico} {canal_c})")
                    else:
                        if st.button(f"🚀 Enviar por {canal_sel}", type="primary", key=f"btn_send_{c_name}", width="stretch"):
                            st.session_state["canales_custom"][c_name] = canal_sel
                            st.session_state["campanas_enviadas"].add(c_name)
                            st.rerun()

        if n_enviados > 0:
            st.markdown(
                f'<div class="flow-banner">✓ <strong>{fmt_int(n_enviados)} mensajes enviados</strong>. '
                f'Pasa a <strong>🔥 Cierre · Leads calientes</strong> para simular respuestas y chatear por WhatsApp con un Lead caliente.</div>',
                unsafe_allow_html=True,
            )

        # Ubicación y búsqueda de clientes impactados
        st.markdown(
            '<div class="section-title"><span>🔎</span><span>Ubicar clientes impactados por estas campañas</span></div>',
            unsafe_allow_html=True,
        )
        f1, f2, f3 = st.columns([1.4, 1.5, 1.1])
        with f1:
            filtro_camp = st.selectbox(
                "Filtrar por campaña aprobada",
                options=["Todas las aprobadas"] + camps_aprobadas,
                key="asesor_filtro_camp",
            )
        with f2:
            buscar_id = st.text_input(
                "Buscar cliente por ID_REGISTRO",
                placeholder="Ej. pega o escribe un ID para ver ficha y razones SHAP",
                key="asesor_buscar_id",
            ).strip()
        with f3:
            st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            st.caption(f"Mostrando clientes ordenados por mayor probabilidad.")

        df_view = df_aprobados_pool.copy()
        if filtro_camp != "Todas las aprobadas":
            df_view = df_view[df_view["CAMPANA"] == filtro_camp]
        if buscar_id:
            df_view = df_view[df_view["ID_REGISTRO"].str.contains(buscar_id, case=False, na=False)]
        df_view = df_view.sort_values("PROBABILIDAD", ascending=False)

        # Si el usuario busca y encuentra un cliente específico (o selecciona el primero de la búsqueda), mostrar ficha individual
        if buscar_id and not df_view.empty:
            cli = df_view.iloc[0]
            cid = str(cli["ID_REGISTRO"])
            ya_env_cli = (cli["CAMPANA"] in st.session_state["campanas_enviadas"]) or (cid in st.session_state["envios_individuales"])
            canal_cli = get_canal_final(resumen["by_name"][cli["CAMPANA"]])

            with st.container(border=True):
                fc1, fc2 = st.columns([2.2, 1.1])
                with fc1:
                    st.markdown(f"**Ficha del cliente `ID {cid}`** · Campaña: **{cli['CAMPANA']}** · Probabilidad: **{cli['PROBABILIDAD']*100:.1f}%**")
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("SOW banco", fmt_pct(cli.get("SOW_ENT")))
                    m2.metric("Deuda otras ent.", fmt_soles(cli.get("DEUDA_OTRAS")))
                    m3.metric("Avance cuotas", fmt_pct(cli.get("AVANCE_CUOTAS")))
                    m4.metric("Uso tarjeta", fmt_soles(cli.get("USO_TARJETA")))
                    st.caption(
                        f"**3 señales reales del modelo (TreeSHAP):** "
                        f"1) {cli.get('RAZON_1', '—')} · 2) {cli.get('RAZON_2', '—')} · 3) {cli.get('RAZON_3', '—')}"
                    )
                with fc2:
                    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
                    if ya_env_cli:
                        st.success(f"✓ Mensaje ya enviado ({canal_cli})")
                    else:
                        canal_ind = st.radio("Canal", ["WhatsApp", "Push app"], horizontal=True, key=f"ind_c_{cid}")
                        if st.button(f"📤 Enviar a cliente {cid}", type="primary", width="stretch", key=f"ind_send_{cid}"):
                            st.session_state["envios_individuales"][cid] = {
                                "campana": str(cli["CAMPANA"]),
                                "canal": canal_ind,
                                "fecha": _hora_actual(),
                            }
                            st.rerun()

        # Tabla de clientes impactados (top 150)
        tabla_cli = df_view.head(150).copy()
        if tabla_cli.empty:
            st.info("No hay clientes que coincidan con ese filtro.")
        else:
            camps_env_set = st.session_state["campanas_enviadas"]
            indiv_dict = st.session_state["envios_individuales"]
            tabla_cli["Estado envío"] = tabla_cli.apply(
                lambda r: "✓ Enviado" if (r["CAMPANA"] in camps_env_set or r["ID_REGISTRO"] in indiv_dict) else "Pendiente",
                axis=1,
            )
            tabla_cli["Canal"] = tabla_cli["CAMPANA"].map(lambda cn: get_canal_final(resumen["by_name"][cn]))
            tabla_cli["Probabilidad"] = (tabla_cli["PROBABILIDAD"] * 100).round(1).astype(str) + "%"
            tabla_cli["SOW %"] = tabla_cli["SOW_ENT"].map(lambda x: fmt_pct(x))
            tabla_cli["Deuda externa"] = tabla_cli["DEUDA_OTRAS"].map(fmt_soles)
            tabla_cli["Avance %"] = tabla_cli["AVANCE_CUOTAS"].map(lambda x: fmt_pct(x))

            st.dataframe(
                tabla_cli[["ID_REGISTRO", "CAMPANA", "Canal", "Probabilidad", "SOW %", "Deuda externa", "Avance %", "Estado envío"]].rename(
                    columns={"ID_REGISTRO": "ID Cliente", "CAMPANA": "Campaña"}
                ),
                width="stretch",
                hide_index=True,
                height=340,
            )
            st.caption(f"Mostrando {len(tabla_cli)} de {fmt_int(len(df_view))} clientes filtrados. Copia cualquier `ID Cliente` arriba para ver su ficha detallada y razones SHAP.")

    # -----------------------------------------------------------------------
    # SUB-MENÚ 2B: 🔥 CIERRE · LEADS CALIENTES (FULL SIMULADO)
    # -----------------------------------------------------------------------
    elif sub_asesor == SUB_CIERRE:
        if n_enviados == 0:
            st.markdown(
                """
                <div class="ia-brief-box" style="border-color:#5a4320;background:#231f18;">
                    <div class="ia-brief-tag" style="color:#EF9F27;background:#3a2c12;border-color:#694d1e;">📤 Todavía no hay mensajes enviados</div>
                    <p class="ia-brief-text">
                        Primero envía al menos una campaña (o un mensaje individual) en <strong>📤 Envío de mensajes</strong>
                        para que el sistema pueda simular las aperturas y generar los <strong>Leads calientes</strong> listos para cierre.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("← Ir a 📤 Envío de mensajes", type="primary"):
                st.session_state["_pending_sub"] = SUB_ENVIOS
                st.rerun()
            st.stop()

        c_hdr1, c_hdr2 = st.columns([2.8, 1.4])
        with c_hdr1:
            st.markdown(
                '<div class="section-title" style="margin-top:4px;"><span>🔥</span><span>Embudo de Cierre y Leads calientes (Simulación aleatoria)</span></div>',
                unsafe_allow_html=True,
            )
            st.caption(
                "Como no contamos con logs reales de respuestas de clientes, esta vista genera aleatoriamente (ponderado por la probabilidad real del modelo) "
                "qué clientes abrieron el mensaje y respondieron como Leads calientes."
            )
        with c_hdr2:
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            btn_label = "🎲 Generar Leads calientes" if leads_df.empty else "🎲 Generar nueva muestra aleatoria"
            if st.button(btn_label, type="primary", width="stretch"):
                st.session_state["leads_seed"] = int(st.session_state.get("leads_seed", 42)) + 7
                cola_new, emb_new = generar_leads_calientes_simulados(
                    df_enviados,
                    seed=st.session_state["leads_seed"],
                    n_leads_cola=30,
                )
                st.session_state["leads_df"] = cola_new
                st.session_state["leads_embudo"] = emb_new
                st.session_state["estados_cierre"] = {
                    str(cid): "Respondió interesado" for cid in cola_new["ID_REGISTRO"]
                }
                st.session_state["wa_chats"] = {}
                st.session_state["wa_interes"] = {}
                st.session_state["lead_wa_id"] = str(cola_new.iloc[0]["ID_REGISTRO"]) if not cola_new.empty else None
                st.rerun()

        if leads_df.empty:
            st.markdown(
                f"""
                <div class="ia-brief-box">
                    <div class="ia-brief-tag">🎲 Listo para simular respuestas</div>
                    <p class="ia-brief-text">
                        Ya enviaste mensajes a <strong>{fmt_int(n_enviados)} clientes</strong>. Haz clic en
                        <strong>🎲 Generar Leads calientes</strong> para simular aleatoriamente las aperturas y obtener la lista de
                        Leads calientes listos para negociar y cerrar por WhatsApp.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.stop()

        emb = st.session_state["leads_embudo"]
        k1, k2, k3, k4 = st.columns(4)
        for col, (lbl, val, color) in zip(
            [k1, k2, k3, k4],
            [
                ("Mensajes enviados", fmt_int(emb["enviados"]), "#ffffff"),
                ("Abrieron mensaje (sim.)", fmt_int(emb["abrieron"]), "#93c5fd"),
                ("Leads calientes (sim.)", fmt_int(emb["leads_calientes_total"]), "#EF9F27"),
                ("Desembolsos cerrados", fmt_int(n_cierres), "#5DCAA5"),
            ],
        ):
            with col:
                st.markdown(
                    f'<div class="kpi-card"><div class="kpi-label">{lbl}</div>'
                    f'<div class="kpi-value" style="color:{color};">{val}</div></div>',
                    unsafe_allow_html=True,
                )

        st.markdown(
            f'<div class="section-title"><span>🎯</span><span>Cola priorizada de {len(leads_df)} Leads calientes para cierre inmediato</span></div>',
            unsafe_allow_html=True,
        )

        # Selector rápido de acción sobre un Lead caliente
        estados_cierre = st.session_state.get("estados_cierre", {})
        lead_options = [
            f"{r['TEMPERATURA']} · ID {r['ID_REGISTRO']} · {r['CAMPANA']} ({r['PROBABILIDAD']*100:.1f}%) · {fmt_soles(r['MONTO_EST_SOLES'])}"
            for _, r in leads_df.iterrows()
        ]
        id_by_label = {lbl: str(r["ID_REGISTRO"]) for lbl, (_, r) in zip(lead_options, leads_df.iterrows())}

        sel_c1, sel_c2, sel_c3 = st.columns([2.6, 1.2, 1.0])
        with sel_c1:
            lead_lbl_sel = st.selectbox("Selecciona un Lead caliente para gestionar", options=lead_options, key="cierre_sel_lead")
            lead_id_sel = id_by_label[lead_lbl_sel]
        with sel_c2:
            st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            if st.button("💬 Abrir chat WhatsApp", type="primary", width="stretch"):
                st.session_state["lead_wa_id"] = lead_id_sel
                if estados_cierre.get(lead_id_sel) != "Desembolsó":
                    st.session_state["estados_cierre"][lead_id_sel] = "En chat WhatsApp"
                st.session_state["_pending_sub"] = SUB_WHATSAPP
                st.rerun()
        with sel_c3:
            st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            if st.button("✅ Marcar cierre", width="stretch"):
                st.session_state["estados_cierre"][lead_id_sel] = "Desembolsó"
                st.rerun()

        # Tabla completa de Leads calientes
        show_leads = leads_df.copy()
        show_leads["Probabilidad"] = (show_leads["PROBABILIDAD"] * 100).round(1).astype(str) + "%"
        show_leads["Monto est."] = show_leads["MONTO_EST_SOLES"].map(fmt_soles)
        show_leads["Estado cierre"] = show_leads["ID_REGISTRO"].map(lambda x: estados_cierre.get(str(x), "Respondió interesado"))

        st.dataframe(
            show_leads[
                [
                    "TEMPERATURA",
                    "ID_REGISTRO",
                    "TELEFONO_SIM",
                    "CAMPANA",
                    "Probabilidad",
                    "Monto est.",
                    "MOTIVO_INTERES",
                    "ULTIMA_RESP",
                    "Estado cierre",
                ]
            ].rename(
                columns={
                    "TEMPERATURA": "Temp.",
                    "ID_REGISTRO": "ID Cliente",
                    "TELEFONO_SIM": "WhatsApp (sim.)",
                    "CAMPANA": "Campaña",
                    "MOTIVO_INTERES": "Señal de interés (simulada)",
                    "ULTIMA_RESP": "Última resp.",
                }
            ),
            width="stretch",
            hide_index=True,
            height=380,
        )

    # -----------------------------------------------------------------------
    # SUB-MENÚ 2C: 💬 SIMULACIÓN WHATSAPP CON UN LEAD CALIENTE
    # -----------------------------------------------------------------------
    else:
        if leads_df.empty:
            st.markdown(
                """
                <div class="ia-brief-box" style="border-color:#5a4320;background:#231f18;">
                    <div class="ia-brief-tag" style="color:#EF9F27;background:#3a2c12;border-color:#694d1e;">🔥 Aún no hay Leads calientes generados</div>
                    <p class="ia-brief-text">
                        Primero genera la cola de Leads calientes en <strong>🔥 Cierre · Leads calientes</strong>
                        para abrir una simulación real de WhatsApp con cualquiera de ellos.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("← Ir a 🔥 Cierre · Leads calientes", type="primary"):
                st.session_state["_pending_sub"] = SUB_CIERRE
                st.rerun()
            st.stop()

        # Selector del Lead caliente activo
        wa_labels = [
            f"{r['TEMPERATURA']} · ID {r['ID_REGISTRO']} ({r['TELEFONO_SIM']}) · {r['CAMPANA']}"
            for _, r in leads_df.iterrows()
        ]
        wa_ids = [str(r["ID_REGISTRO"]) for _, r in leads_df.iterrows()]
        current_wa_id = st.session_state.get("lead_wa_id")
        default_idx = wa_ids.index(current_wa_id) if current_wa_id in wa_ids else 0

        sel_wa_lbl = st.selectbox(
            "Lead caliente en conversación",
            options=wa_labels,
            index=default_idx,
            key="wa_lead_selector",
        )
        lead_idx = wa_labels.index(sel_wa_lbl)
        lead_row = leads_df.iloc[lead_idx].to_dict()
        lead_id = str(lead_row["ID_REGISTRO"])
        st.session_state["lead_wa_id"] = lead_id

        camp_name = str(lead_row["CAMPANA"])
        camp_info = resumen["by_name"][camp_name]
        msg_campana_enviado = get_mensaje_final(camp_info)

        # Inicializar historial del chat para este Lead la primera vez (mensaje campaña + respuesta IA del cliente)
        if lead_id not in st.session_state["wa_chats"]:
            with st.spinner("Iniciando conversación de WhatsApp con este Lead caliente…"):
                primer_reply = iniciar_chat_lead_ia(lead_row, msg_campana_enviado, api_key=api_key, model_name=selected_model)
            st.session_state["wa_chats"][lead_id] = [
                {"rol": "asesor", "texto": msg_campana_enviado, "hora": "13:10"},
                {"rol": "cliente", "texto": primer_reply, "hora": _hora_actual()},
            ]
            st.session_state["wa_interes"][lead_id] = "interesado"
            if st.session_state["estados_cierre"].get(lead_id) != "Desembolsó":
                st.session_state["estados_cierre"][lead_id] = "En chat WhatsApp"

        historial = st.session_state["wa_chats"][lead_id]
        estado_interes = st.session_state["wa_interes"].get(lead_id, "interesado")
        estado_cierre_lead = st.session_state["estados_cierre"].get(lead_id, "En chat WhatsApp")

        # Layout 2 columnas: Ficha real del cliente (izquierda) + WhatsApp en vivo (derecha)
        col_ficha, col_wa = st.columns([1.05, 1.55])

        with col_ficha:
            interes_badges = {
                "explorando": ("🟡 Explorando opciones", "#3a3117", "#F6C453"),
                "interesado": ("🟠 Interesado · Negociando", "#3b2316", "#FB923C"),
                "listo_para_cerrar": ("🔥 Listo para cerrar desembolso", "#14382d", "#5DCAA5"),
            }
            ib_txt, ib_bg, ib_col = interes_badges.get(estado_interes, interes_badges["interesado"])
            if estado_cierre_lead == "Desembolsó":
                ib_txt, ib_bg, ib_col = ("✅ Crédito desembolsado", "#14382d", "#5DCAA5")

            st.markdown(
                f"""
                <div class="client-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                        <strong style="font-size:15px;color:#fff;">ID {html.escape(lead_id)}</strong>
                        <span class="camp-pill" style="background:{ib_bg};color:{ib_col};">{ib_txt}</span>
                    </div>
                    <div style="font-size:12.5px;color:#9ca3af;margin-bottom:10px;">
                        📱 {html.escape(str(lead_row['TELEFONO_SIM']))} <em>(simulado)</em><br/>
                        📣 Campaña: <strong style="color:#e5e7eb;">{html.escape(camp_name)}</strong><br/>
                        💰 Monto estimado: <strong style="color:#5DCAA5;">{fmt_soles(lead_row['MONTO_EST_SOLES'])}</strong>
                    </div>
                    <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:12px;">
                        <div style="background:#232832;border-radius:8px;padding:8px 10px;">
                            <div style="font-size:11px;color:#9ca3af;">Prob. modelo</div>
                            <div style="font-size:16px;font-weight:700;color:#fff;">{lead_row['PROBABILIDAD']*100:.1f}%</div>
                        </div>
                        <div style="background:#232832;border-radius:8px;padding:8px 10px;">
                            <div style="font-size:11px;color:#9ca3af;">SOW banco</div>
                            <div style="font-size:16px;font-weight:700;color:#fff;">{fmt_pct(lead_row.get('SOW_ENT'))}</div>
                        </div>
                        <div style="background:#232832;border-radius:8px;padding:8px 10px;">
                            <div style="font-size:11px;color:#9ca3af;">Deuda externa</div>
                            <div style="font-size:15px;font-weight:600;color:#fff;">{fmt_soles(lead_row.get('DEUDA_OTRAS'))}</div>
                        </div>
                        <div style="background:#232832;border-radius:8px;padding:8px 10px;">
                            <div style="font-size:11px;color:#9ca3af;">Avance cuotas</div>
                            <div style="font-size:15px;font-weight:600;color:#fff;">{fmt_pct(lead_row.get('AVANCE_CUOTAS'))}</div>
                        </div>
                        <div style="background:#232832;border-radius:8px;padding:8px 10px;">
                            <div style="font-size:11px;color:#9ca3af;">Uso tarjeta</div>
                            <div style="font-size:15px;font-weight:600;color:#fff;">{fmt_soles(lead_row.get('USO_TARJETA'))}</div>
                        </div>
                        <div style="background:#232832;border-radius:8px;padding:8px 10px;">
                            <div style="font-size:11px;color:#9ca3af;">Ingreso mensual</div>
                            <div style="font-size:15px;font-weight:600;color:#fff;">{fmt_soles(lead_row.get('INGRESO'))}</div>
                        </div>
                    </div>
                    <div style="font-size:12px;font-weight:600;color:#d1d5db;margin-bottom:6px;">
                        🔎 Por qué el modelo lo priorizó (TreeSHAP real):
                    </div>
                    <div class="shap-item">1. {html.escape(str(lead_row.get('RAZON_1', '—')))}</div>
                    <div class="shap-item">2. {html.escape(str(lead_row.get('RAZON_2', '—')))}</div>
                    <div class="shap-item">3. {html.escape(str(lead_row.get('RAZON_3', '—')))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            fc_b1, fc_b2 = st.columns(2)
            with fc_b1:
                if estado_cierre_lead == "Desembolsó":
                    st.success("✅ Venta cerrada")
                else:
                    if st.button("✅ Registrar desembolso", type="primary", width="stretch"):
                        st.session_state["estados_cierre"][lead_id] = "Desembolsó"
                        st.rerun()
            with fc_b2:
                if st.button("🔄 Reiniciar chat", width="stretch"):
                    st.session_state["wa_chats"].pop(lead_id, None)
                    st.session_state["wa_interes"].pop(lead_id, None)
                    st.rerun()

        with col_wa:
            # Renderizar ventana estilo WhatsApp Dark (HTML compacto sin sangrías para que Markdown nunca lo trate como código)
            bubbles_html = []
            for m in historial:
                txt_safe = html.escape(m["texto"]).replace("\n", "<br/>")
                hora_safe = html.escape(m.get("hora", _hora_actual()))
                if m["rol"] == "asesor":
                    bubbles_html.append(
                        f'<div class="wa-row-out"><div class="wa-bubble-out">'
                        f'<div class="wa-sender" style="color:#7ce0c3;">Asesor Comercial</div>'
                        f'<div>{txt_safe}</div>'
                        f'<div class="wa-time">{hora_safe}<span class="wa-ticks">✓✓</span></div>'
                        f'</div></div>'
                    )
                else:
                    bubbles_html.append(
                        f'<div class="wa-row-in"><div class="wa-bubble-in">'
                        f'<div class="wa-sender" style="color:#53BDEB;">Cliente {html.escape(lead_id)} (IA)</div>'
                        f'<div>{txt_safe}</div>'
                        f'<div class="wa-time">{hora_safe}</div>'
                        f'</div></div>'
                    )

            iniciales = lead_id[-2:] if len(lead_id) >= 2 else "CL"
            wa_html = _clean_html(
                f"""
                <div class="wa-shell">
                    <div class="wa-header">
                        <div style="display:flex;align-items:center;gap:11px;">
                            <div class="wa-avatar">{html.escape(iniciales)}</div>
                            <div>
                                <div style="font-size:14px;font-weight:600;color:#E9EDEF;">Cliente ID {html.escape(lead_id)}</div>
                                <div style="font-size:11.5px;color:#8696A0;">{html.escape(str(lead_row['TELEFONO_SIM']))} · en línea · Lead caliente simulado</div>
                            </div>
                        </div>
                        <div style="font-size:11.5px;color:#00A884;font-weight:600;">WhatsApp Business · Simulador IA</div>
                    </div>
                    <div class="wa-chat-body">{''.join(bubbles_html)}</div>
                </div>
                """
            )
            st.markdown(wa_html, unsafe_allow_html=True)

            # Botones rápidos de Copiloto IA / Avance automático
            ac1, ac2 = st.columns(2)
            with ac1:
                if st.button("✨ Sugerir respuesta del asesor (IA)", width="stretch"):
                    with st.spinner("Copiloto IA redactando respuesta…"):
                        sug = sugerir_respuesta_asesor_ia(lead_row, historial, api_key=api_key, model_name=selected_model)
                    st.session_state["_pending_wa_input"] = sug
                    st.rerun()
            with ac2:
                if st.button("⚡ Simular 1 turno completo (Asesor ↔ Cliente)", width="stretch"):
                    with st.spinner(f"Simulando intercambio en vivo con {short_mdl}…"):
                        msg_as = sugerir_respuesta_asesor_ia(lead_row, historial, api_key=api_key, model_name=selected_model)
                        historial.append({"rol": "asesor", "texto": msg_as, "hora": _hora_actual()})
                        resp_cli = responder_como_cliente_ia(lead_row, historial, api_key=api_key, model_name=selected_model)
                        historial.append({"rol": "cliente", "texto": resp_cli["respuesta"], "hora": _hora_actual()})
                        st.session_state["wa_interes"][lead_id] = resp_cli["interes_cierre"]
                    st.rerun()

            # Caja de envío manual como Asesor Comercial
            in_col, send_col = st.columns([3.8, 1.0])
            with in_col:
                msg_asesor = st.text_input(
                    "Mensaje del asesor",
                    key="wa_input_text",
                    placeholder="Escribe como asesor comercial (ej. ofrecer cuota, plazo o enlace de desembolso)…",
                    label_visibility="collapsed",
                )
            with send_col:
                if st.button("Enviar ➤", type="primary", width="stretch"):
                    if msg_asesor.strip():
                        historial.append({"rol": "asesor", "texto": msg_asesor.strip(), "hora": _hora_actual()})
                        with st.spinner("El cliente está escribiendo…"):
                            resp_cli = responder_como_cliente_ia(lead_row, historial, api_key=api_key, model_name=selected_model)
                        historial.append({"rol": "cliente", "texto": resp_cli["respuesta"], "hora": _hora_actual()})
                        st.session_state["wa_interes"][lead_id] = resp_cli["interes_cierre"]
                        st.session_state["_pending_wa_input"] = ""
                        st.rerun()
