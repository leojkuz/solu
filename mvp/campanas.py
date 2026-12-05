"""Motor determinista que perfila la cartera real para el agente IA y ejecuta las 4 reglas que la IA descubre."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

EXCLUIDO_RIESGO = "Excluido: riesgo"
EXCLUIDO_BAJA = "Excluido: baja probabilidad"

ALLOWED_COLS = {
    "PROBABILIDAD": ("Prob.", "%"),
    "SOW_ENT": ("SOW", "%"),
    "DEUDA_OTRAS": ("Deuda afuera", "S/"),
    "AVANCE_CUOTAS": ("Avance", "%"),
    "USO_TARJETA": ("Tarjeta", "S/"),
    "TASA_ACTUAL": ("Tasa", "%"),
    "INGRESO": ("Ingreso", "S/"),
    "RATIOSALDO_3M": ("Var. deuda 3m", "x"),
}
ALLOWED_OPS = {">=", ">", "<=", "<"}

PILL_STYLES: dict[str, tuple[str, str]] = {
    "red": ("rgba(226, 75, 74, 0.18)", "#F09595"),
    "green": ("rgba(29, 158, 117, 0.18)", "#5DCAA5"),
    "amber": ("rgba(239, 159, 39, 0.18)", "#EF9F27"),
    "blue": ("rgba(133, 183, 235, 0.16)", "#85B7EB"),
    "gray": ("rgba(255, 255, 255, 0.08)", "#B4B2A9"),
}


def fmt_int(n: int | float) -> str:
    """Formatea enteros con espacio como separador de miles (ej. 9 900)."""
    return f"{int(round(n)):,}".replace(",", " ")


def _safe_quantiles(s: pd.Series, qs: list[float]) -> dict[str, float]:
    clean = s.dropna()
    if clean.empty:
        return {}
    return {f"p{int(q * 100)}": round(float(clean.quantile(q)), 3) for q in qs}


def construir_perfil_estadistico(df: pd.DataFrame) -> dict[str, Any]:
    """Resume estadísticamente la cartera cargada (solo agregados, cero filas) para que la IA descubra 4 patrones."""
    total = int(len(df))
    sanos = df[df["PASA_FILTRO_RIESGO"].astype(bool)]
    n_riesgo = total - int(len(sanos))

    prob_q = _safe_quantiles(sanos["PROBABILIDAD"], [0.25, 0.50, 0.65, 0.70, 0.75, 0.80, 0.90])
    q70 = float(sanos["PROBABILIDAD"].quantile(0.70)) if len(sanos) else 0.24
    q80 = float(sanos["PROBABILIDAD"].quantile(0.80)) if len(sanos) else 0.30

    top30 = sanos[sanos["PROBABILIDAD"] >= q70]
    top20 = sanos[sanos["PROBABILIDAD"] >= q80]

    # Top razones TreeSHAP en el pool elegible
    razon_cnt: Counter[str] = Counter()
    for rc in ("RAZON_1", "RAZON_2", "RAZON_3"):
        if rc in top30.columns:
            razon_cnt.update(v for v in top30[rc].dropna().astype(str) if v.strip())

    var_stats: dict[str, Any] = {}
    for col in ("SOW_ENT", "DEUDA_OTRAS", "AVANCE_CUOTAS", "USO_TARJETA", "TASA_ACTUAL", "INGRESO", "RATIOSALDO_3M"):
        if col in top30.columns and top30[col].notna().any():
            var_stats[col] = _safe_quantiles(top30[col], [0.25, 0.50, 0.75])

    # Señales cruzadas para que el agente identifique patrones con masa crítica real
    patrones_base = {
        "top20_total_sanos": int(len(top20)),
        "top20_bajo_sow_lt50": int((top20["SOW_ENT"].fillna(100) < 50).sum()),
        "top20_sow_ge50_y_avance_ge50": int(((top20["SOW_ENT"].fillna(100) >= 50) & (top20["AVANCE_CUOTAS"].fillna(0) >= 50)).sum()),
        "top20_alto_uso_tarjeta_ge3000": int((top20["USO_TARJETA"].fillna(0) >= 3000).sum()),
        "top20_tasa_alta_ge35": int((top20["TASA_ACTUAL"].fillna(0) >= 35).sum()),
        "top20_deuda_afuera_ge10000": int((top20["DEUDA_OTRAS"].fillna(0) >= 10000).sum()),
        "top20_sow_ge50_resto": int(((top20["SOW_ENT"].fillna(100) >= 50) & (top20["AVANCE_CUOTAS"].fillna(0) < 50)).sum()),
        "tramo_medio_p70_p80_sanos": int(len(top30) - len(top20)),
    }

    return {
        "total_clientes": total,
        "clientes_sanos": int(len(sanos)),
        "excluidos_riesgo": n_riesgo,
        "tasa_esperada_cartera_pct": round(float(df["PROBABILIDAD"].mean()) * 100, 2) if total else 19.0,
        "cuantiles_probabilidad_sanos": prob_q,
        "cuantiles_variables_en_top30_sanos": var_stats,
        "tamanos_referenciales_en_cartera": patrones_base,
        "top_senales_shap_cartera": [r for r, _ in razon_cnt.most_common(8)],
    }


def plan_respaldo_cuantiles(df: pd.DataFrame) -> dict[str, Any]:
    """Plan de respaldo determinista calibrado a la base cargada si no hay API key o falla Gemini."""
    sanos = df[df["PASA_FILTRO_RIESGO"].astype(bool)]
    q80 = round(float(sanos["PROBABILIDAD"].quantile(0.80)), 4) if len(sanos) else 0.30
    q70 = round(float(sanos["PROBABILIDAD"].quantile(0.70)), 4) if len(sanos) else 0.24

    return {
        "origen_analisis": "Respaldo calibrado (sin API)",
        "resumen_cartera": (
            "Se identificaron 4 patrones accionables sobre los clientes sanos con mayor propensión: "
            "fuga hacia otras entidades, clientes cercanos a terminar cuotas, clientes principales activos "
            "y un segmento de interés moderado."
        ),
        "umbral_baja_prob": q70,
        "campanas": [
            {
                "nombre": "Compra de deuda",
                "segmento": "Riesgo de fuga",
                "color_pill": "red",
                "canal": "WhatsApp",
                "patron_detectado": "Alta propensión a pedir crédito con menos de la mitad de su deuda en nuestra entidad.",
                "decision": "Ofrecer consolidación y mejora de cuota vía WhatsApp antes que la competencia.",
                "mensaje": "Junta tus créditos en una sola cuota más cómoda. Tienes una oferta preaprobada, revísala aquí.",
                "reglas": [
                    {"col": "PROBABILIDAD", "op": ">=", "val": q80},
                    {"col": "SOW_ENT", "op": "<", "val": 50},
                ],
                "origen": "Plantilla",
            },
            {
                "nombre": "Renovación",
                "segmento": "Por terminar su crédito",
                "color_pill": "green",
                "canal": "Push app",
                "patron_detectado": "Clientes fieles de alta probabilidad que ya pagaron al menos la mitad de su crédito.",
                "decision": "Activar renovación anticipada por notificación Push en la app.",
                "mensaje": "¡Te faltan pocas cuotas! Renueva tu crédito con condiciones preferenciales.",
                "reglas": [
                    {"col": "PROBABILIDAD", "op": ">=", "val": q80},
                    {"col": "AVANCE_CUOTAS", "op": ">=", "val": 50},
                ],
                "origen": "Plantilla",
            },
            {
                "nombre": "Ampliación preaprobada",
                "segmento": "Cliente principal",
                "color_pill": "green",
                "canal": "Push app",
                "patron_detectado": "Clientes de alta probabilidad con la mayor parte de su deuda concentrada en el banco.",
                "decision": "Ofrecer ampliación preaprobada rápida para retener su nueva necesidad de liquidez.",
                "mensaje": "Por tu buen historial, tienes un monto adicional disponible. Revísalo aquí.",
                "reglas": [
                    {"col": "PROBABILIDAD", "op": ">=", "val": q80},
                ],
                "origen": "Plantilla",
            },
            {
                "nombre": "Recordatorio suave",
                "segmento": "Interés medio",
                "color_pill": "gray",
                "canal": "Push app",
                "patron_detectado": "Clientes sanos con propensión por encima del promedio que requieren un recordatorio ligero.",
                "decision": "Enviar invitación no invasiva por Push app para simular crédito en 1 minuto.",
                "mensaje": "¿Pensando en un proyecto? Simula tu crédito en 1 minuto.",
                "reglas": [],
                "origen": "Plantilla",
            },
        ],
    }


def _formatear_reglas(reglas: list[dict[str, Any]], umbral_baja: float, es_ultimo: bool) -> str:
    """Convierte las reglas ejecutables de la IA en una etiqueta legible para el asesor."""
    if not reglas:
        if es_ultimo:
            return f"Resto elegible (Prob ≥ {umbral_baja * 100:.0f}%)"
        return f"Prob ≥ {umbral_baja * 100:.0f}%"

    op_sym = {">=": "≥", "<=": "≤", ">": ">", "<": "<"}
    partes: list[str] = []
    for r in reglas:
        col = str(r.get("col", ""))
        op = str(r.get("op", ">="))
        if col not in ALLOWED_COLS or op not in ALLOWED_OPS:
            continue
        lbl, unit = ALLOWED_COLS[col]
        val = float(r.get("val", 0))
        if col == "PROBABILIDAD":
            v_str = f"{val * 100:.0f}%" if val <= 1.0 else f"{val:.0f}%"
        elif unit == "S/":
            v_str = f"S/ {fmt_int(val)}"
        elif unit == "%":
            v_str = f"{val:.0f}%"
        else:
            v_str = f"{val:.2f}x"
        partes.append(f"{lbl} {op_sym[op]} {v_str}")
    return " · ".join(partes) if partes else f"Prob ≥ {umbral_baja * 100:.0f}%"


def _eval_reglas(df: pd.DataFrame, reglas: list[dict[str, Any]]) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for r in reglas:
        col = str(r.get("col", ""))
        op = str(r.get("op", ""))
        if col not in ALLOWED_COLS or col not in df.columns or op not in ALLOWED_OPS:
            continue
        try:
            val = float(r["val"])
            if col == "PROBABILIDAD" and val > 1.0:
                val = val / 100.0
        except Exception:
            continue
        s = df[col]
        if op == ">=":
            mask &= s.notna() & (s >= val)
        elif op == ">":
            mask &= s.notna() & (s > val)
        elif op == "<=":
            mask &= s.notna() & (s <= val)
        elif op == "<":
            mask &= s.notna() & (s < val)
    return mask


def aplicar_plan_campanas(df: pd.DataFrame, plan_ia: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Ejecuta de forma 100% determinista las 4 reglas propuestas por la IA sobre los clientes reales."""
    sanos_mask = df["PASA_FILTRO_RIESGO"].astype(bool)
    sanos_probs = df.loc[sanos_mask, "PROBABILIDAD"]

    # Acotar umbral_baja_prob en un rango sano [p55, p78] para evitar exclusiones extremas
    lo_b = float(sanos_probs.quantile(0.55)) if len(sanos_probs) else 0.16
    hi_b = float(sanos_probs.quantile(0.78)) if len(sanos_probs) else 0.28
    raw_umbral = float(plan_ia.get("umbral_baja_prob", float(sanos_probs.quantile(0.70)) if len(sanos_probs) else 0.24))
    if raw_umbral > 1.0:
        raw_umbral /= 100.0
    umbral_baja = float(np.clip(raw_umbral, lo_b, hi_b))

    out = df.copy()
    out["CAMPANA"] = EXCLUIDO_BAJA
    out["CANAL"] = "—"
    out["SEGMENTO"] = "—"

    out.loc[~sanos_mask, "CAMPANA"] = EXCLUIDO_RIESGO
    disponible = sanos_mask & (out["PROBABILIDAD"] >= umbral_baja)

    raw_camps = plan_ia.get("campanas", [])[:4]
    if len(raw_camps) < 4:
        fallback = plan_respaldo_cuantiles(df)
        raw_camps = fallback["campanas"]
        umbral_baja = fallback["umbral_baja_prob"]
        disponible = sanos_mask & (out["PROBABILIDAD"] >= umbral_baja)

    resumen_lista: list[dict[str, Any]] = []
    campanas_orden: list[str] = []

    for idx, c in enumerate(raw_camps):
        nombre = str(c["nombre"]).strip()
        segmento = str(c.get("segmento", "Segmento IA")).strip()
        canal = "WhatsApp" if str(c.get("canal", "")).lower().startswith("whats") else "Push app"
        color_key = str(c.get("color_pill", "green")).lower()
        pill_bg, pill_color = PILL_STYLES.get(color_key, PILL_STYLES["green"])
        reglas = c.get("reglas") if isinstance(c.get("reglas"), list) else []
        es_ultimo = idx == len(raw_camps) - 1

        if es_ultimo:
            # El 4to perfil captura el resto del pool elegible (garantiza cobertura limpia sin huérfanos)
            sel_mask = disponible.copy()
            regla_txt = _formatear_reglas(reglas, umbral_baja, es_ultimo=True)
        else:
            sel_mask = disponible & _eval_reglas(out, reglas)
            regla_txt = _formatear_reglas(reglas, umbral_baja, es_ultimo=False)

        out.loc[sel_mask, "CAMPANA"] = nombre
        out.loc[sel_mask, "CANAL"] = canal
        out.loc[sel_mask, "SEGMENTO"] = segmento
        disponible = disponible & (~sel_mask)

        sub = out[sel_mask]
        n_cli = int(len(sub))
        cred_esp = int(round(float(sub["PROBABILIDAD"].sum()))) if n_cli else 0
        prob_prom = float(sub["PROBABILIDAD"].mean()) if n_cli else 0.0

        campanas_orden.append(nombre)
        resumen_lista.append(
            {
                "nombre": nombre,
                "segmento": segmento,
                "canal": canal,
                "pill_bg": pill_bg,
                "pill_color": pill_color,
                "max_chars": 300 if canal == "WhatsApp" else 160,
                "target_chars": 200 if canal == "WhatsApp" else 120,
                "patron_detectado": str(c.get("patron_detectado", c.get("motivo", ""))).strip(),
                "decision": str(c.get("decision", "")).strip(),
                "mensaje": str(c.get("mensaje", "")).strip(),
                "origen": str(c.get("origen", "Generado con IA")).strip(),
                "regla_texto": regla_txt,
                "clientes": n_cli,
                "creditos_esperados": cred_esp,
                "prob_promedio": prob_prom,
            }
        )

    # Validación de seguridad: si alguna caja quedó casi vacía (< 50 clientes), caer al plan calibrado para garantizar 4 cajas sólidas
    if any(c["clientes"] < 50 for c in resumen_lista) and plan_ia.get("origen_analisis") != "Respaldo calibrado (sin API)":
        fb = plan_respaldo_cuantiles(df)
        # Mantener el resumen/textos que sí sirvan pero con reglas calibradas seguras
        return aplicar_plan_campanas(df, fb)

    n_exc_baja = int((out["CAMPANA"] == EXCLUIDO_BAJA).sum())
    n_exc_riesgo = int((out["CAMPANA"] == EXCLUIDO_RIESGO).sum())
    resumen = {
        "origen_analisis": plan_ia.get("origen_analisis", "Análisis IA (Gemini 3.5 Flash Lite)"),
        "resumen_cartera": plan_ia.get("resumen_cartera", ""),
        "resumen_intro": plan_ia.get("resumen_intro", ""),
        "resumen_vinetas": plan_ia.get("resumen_vinetas", []),
        "resumen_cierre": plan_ia.get("resumen_cierre", ""),
        "umbral_baja_prob": umbral_baja,
        "campanas": resumen_lista,
        "orden": campanas_orden,
        "by_name": {c["nombre"]: c for c in resumen_lista},
        "total_clientes_cartera": int(len(out)),
        "clientes_en_campanas": sum(c["clientes"] for c in resumen_lista),
        "creditos_esperados": sum(c["creditos_esperados"] for c in resumen_lista),
        "excluidos_baja": n_exc_baja,
        "excluidos_riesgo": n_exc_riesgo,
    }
    return out, resumen


def simular_resultados_estados(
    df_activos: pd.DataFrame,
    estados_actuales: dict[str, str],
    seed: int = 42,
) -> dict[str, str]:
    """Simula resultados para la demo usando la probabilidad real de cada cliente."""
    nuevos = dict(estados_actuales)
    enviados_mask = df_activos["ID_REGISTRO"].map(lambda x: nuevos.get(x) == "Enviado")
    sub = df_activos[enviados_mask]
    if sub.empty:
        return nuevos

    rng = np.random.default_rng(seed)
    u_desem = rng.random(len(sub))
    u_abrio = rng.random(len(sub))
    probs = sub["PROBABILIDAD"].to_numpy(dtype=np.float64)
    ids = sub["ID_REGISTRO"].to_numpy()

    desembolso = u_desem < probs
    abrio = (~desembolso) & (u_abrio < 0.50)

    for cid, d_flag, a_flag in zip(ids, desembolso, abrio):
        if d_flag:
            nuevos[str(cid)] = "Desembolsó"
        elif a_flag:
            nuevos[str(cid)] = "Abrió"
    return nuevos


def _motivo_interes_por_perfil(row: pd.Series, rng: np.random.Generator) -> str:
    """Genera una señal de interés simulada coherente con las variables reales del cliente."""
    camp = str(row.get("CAMPANA", "")).lower()
    sow = float(row.get("SOW_ENT", 50.0)) if pd.notna(row.get("SOW_ENT")) else 50.0
    tarjeta = float(row.get("USO_TARJETA", 0.0)) if pd.notna(row.get("USO_TARJETA")) else 0.0
    avance = float(row.get("AVANCE_CUOTAS", 0.0)) if pd.notna(row.get("AVANCE_CUOTAS")) else 0.0

    if "compra" in camp or "consolid" in camp or sow < 50:
        opciones = [
            "Preguntó por tasa para juntar deudas de otros bancos",
            "Quiere reducir su cuota mensual consolidando créditos",
            "Solicitó simulación de compra de deuda por WhatsApp",
        ]
    elif "tarjeta" in camp or tarjeta >= 3000:
        opciones = [
            "Pidió pasar consumos de tarjeta a cuotas fijas",
            "Consultó por línea adicional para cubrir gastos del mes",
            "Interesado en tasa preferencial frente a su tarjeta actual",
        ]
    elif "renov" in camp or "avance" in camp or avance >= 45:
        opciones = [
            "Le faltan pocas cuotas y preguntó por renovación rápida",
            "Quiere ampliar su crédito actual manteniendo cuota similar",
            "Pidió confirmar monto máximo preaprobado para desembolso hoy",
        ]
    else:
        opciones = [
            "Hizo clic en simular crédito y pidió contacto por WhatsApp",
            "Consultó requisitos y plazo de desembolso inmediato",
            "Interesado en financiamiento personal para proyecto del mes",
        ]
    return str(rng.choice(opciones))


def generar_leads_calientes_simulados(
    df_enviados: pd.DataFrame,
    seed: int = 42,
    n_leads_cola: int = 30,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Simula aleatoriamente (ponderado por probabilidad real) aperturas y Leads calientes desde los envíos.

    Retorna:
      - DataFrame con la cola priorizada de Leads calientes (hasta `n_leads_cola` clientes reales).
      - Diccionario con totales del embudo simulado (`enviados`, `abrieron`, `leads_calientes_total`).
    """
    if df_enviados.empty:
        return pd.DataFrame(), {"enviados": 0, "abrieron": 0, "leads_calientes_total": 0}

    rng = np.random.default_rng(seed)
    n_env = len(df_enviados)
    probs = np.clip(df_enviados["PROBABILIDAD"].to_numpy(dtype=np.float64), 0.02, 0.95)

    # Apertura simulada (entre ~38% y ~68% según propensión real)
    p_abrir = np.clip(0.32 + 0.55 * probs, 0.30, 0.72)
    abrio_mask = rng.random(n_env) < p_abrir
    n_abrieron = int(abrio_mask.sum())

    # Respuesta con interés (Lead caliente) entre quienes abrieron
    p_lead = np.clip(0.08 + 0.35 * probs, 0.05, 0.42)
    lead_mask = abrio_mask & (rng.random(n_env) < p_lead)
    n_leads_total = int(lead_mask.sum())

    # Garantizar al menos algunos leads si hubo envíos muy pequeños (ej. envío individual en demo)
    if n_leads_total == 0:
        idx_pick = rng.choice(n_env, size=min(n_env, 5), replace=False)
        lead_mask = np.zeros(n_env, dtype=bool)
        lead_mask[idx_pick] = True
        n_leads_total = int(lead_mask.sum())
        n_abrieron = max(n_abrieron, n_leads_total)

    pool = df_enviados.loc[lead_mask].copy()
    # Muestrear una cola manejable para el asesor priorizando clientes con alta probabilidad y diversidad de campañas
    k = min(len(pool), n_leads_cola)
    pesos = pool["PROBABILIDAD"].to_numpy(dtype=np.float64) ** 1.5
    pesos = pesos / pesos.sum()
    chosen_idx = rng.choice(len(pool), size=k, replace=False, p=pesos)
    cola = pool.iloc[chosen_idx].copy().sort_values("PROBABILIDAD", ascending=False).reset_index(drop=True)

    # Atributos simulados para demo comercial (claramente marcados como simulados en UI)
    telefonos: list[str] = []
    motivos: list[str] = []
    montos_est: list[int] = []
    temperaturas: list[str] = []
    hace_mins: list[str] = []

    for _, r in cola.iterrows():
        pref = int(rng.integers(910, 999))
        mid = int(rng.integers(100, 999))
        end = int(rng.integers(100, 999))
        telefonos.append(f"+51 {pref} {mid} {end}")
        motivos.append(_motivo_interes_por_perfil(r, rng))

        ingreso = float(r["INGRESO"]) if pd.notna(r.get("INGRESO")) and float(r["INGRESO"]) > 0 else 2800.0
        deuda_ext = float(r["DEUDA_OTRAS"]) if pd.notna(r.get("DEUDA_OTRAS")) else 0.0
        base_m = max(4000.0, min(65000.0, ingreso * float(rng.uniform(2.5, 5.5)) + deuda_ext * 0.35))
        montos_est.append(int(round(base_m / 500.0) * 500))

        prob_val = float(r["PROBABILIDAD"])
        temperaturas.append("🔥 Muy caliente" if prob_val >= 0.38 else "🟠 Caliente")
        mins = int(rng.integers(2, 48))
        hace_mins.append(f"Hace {mins} min")

    cola["TELEFONO_SIM"] = telefonos
    cola["MOTIVO_INTERES"] = motivos
    cola["MONTO_EST_SOLES"] = montos_est
    cola["TEMPERATURA"] = temperaturas
    cola["ULTIMA_RESP"] = hace_mins

    embudo = {
        "enviados": n_env,
        "abrieron": n_abrieron,
        "leads_calientes_total": n_leads_total,
    }
    return cola, embudo

