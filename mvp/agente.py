"""Agente analítico y comercial con Google Gemini 3.5 Flash Lite.

1. Analiza el perfil estadístico agregado de la cartera cargada (cero datos personales/filas).
2. Descubre 4 patrones accionables con sus 4 reglas de segmentación ejecutables en Python.
3. Propone 4 decisiones comerciales (nombre, segmento, canal, motivo y mensaje digital).
4. Permite al asesor editar y refinar cualquier mensaje con IA antes de aprobar.
"""

from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd
import requests

from mvp.campanas import ALLOWED_COLS, ALLOWED_OPS, construir_perfil_estadistico, plan_respaldo_cuantiles

SYSTEM_PROMPT_DESCUBRIMIENTO = """Eres un agente senior de analítica bancaria y estrategia comercial que le explica las decisiones de forma MUY clara, sencilla y directa al Gerente Comercial de un banco peruano (sin tecnicismos).
Recibirás el perfil estadístico REAL (agregado) de la cartera de clientes del mes puntuada por nuestro modelo predictivo de propensión a desembolso de crédito.

Tu tarea es analizar los números del perfil y proponer un plan de 4 campañas digitales personalizadas en JSON con esta estructura exacta:
{
  "resumen_intro": "1 frase corta y directa explicando que al revisar los datos del mes encontraste 4 tipos claros de clientes con buena chance de tomar un crédito.",
  "resumen_vinetas": [
    "Perfil 1 (Nombre corto): explicación súper simple de quiénes son, qué acción recomendamos y por qué conviene hacerlo ahora.",
    "Perfil 2 (Nombre corto): explicación súper simple de quiénes son, qué acción recomendamos y por qué conviene hacerlo ahora.",
    "Perfil 3 (Nombre corto): explicación súper simple de quiénes son, qué acción recomendamos y por qué conviene hacerlo ahora.",
    "Perfil 4 (Nombre corto): explicación súper simple de quiénes son, qué acción recomendamos y por qué conviene hacerlo ahora."
  ],
  "umbral_baja_prob": 0.24,
  "campanas": [
    {
      "nombre": "Nombre corto y claro de la campaña (2-4 palabras)",
      "segmento": "Etiqueta corta del perfil (2-3 palabras)",
      "color_pill": "red | green | amber | blue | gray",
      "canal": "WhatsApp | Push app",
      "patron_detectado": "1 frase corta (máx 20 palabras) explicando el patrón real de datos encontrado.",
      "decision": "1 frase corta (máx 18 palabras) con la decisión comercial concreta para el asesor.",
      "mensaje": "Mensaje listo para enviar al cliente.",
      "reglas": [
        {"col": "PROBABILIDAD", "op": ">=", "val": 0.30},
        {"col": "SOW_ENT", "op": "<", "val": 50}
      ]
    }
  ]
}

REGLAS TÉCNICAS ESTRICTAS (CRÍTICO):
1. Devuelve EXACTAMENTE 4 campañas en "campanas", ordenadas por prioridad (de la 1 a la 4). Python las evaluará secuencialmente sobre los clientes sanos con PROBABILIDAD >= umbral_baja_prob (cada cliente cae solo en la primera campaña que cumpla).
2. Las 3 primeras campañas deben usar entre 1 y 2 reglas numéricas claras usando SOLO estas columnas válidas:
   - PROBABILIDAD (decimal 0 a 1, ej. 0.30)
   - SOW_ENT (porcentaje 0 a 100, ej. 50)
   - DEUDA_OTRAS (soles, ej. 5000 o 10000)
   - AVANCE_CUOTAS (porcentaje 0 a 100, ej. 50)
   - USO_TARJETA (soles, ej. 3000)
   - TASA_ACTUAL (porcentaje, ej. 35)
   - INGRESO (soles, ej. 3000)
   Operadores permitidos: ">=", ">", "<=", "<".
3. Usa cortes realistas basados en los cuantiles y tamaños referenciales del JSON para que CADA UNA de las 4 campañas tenga al menos 500 clientes reales (no pongas umbrales extremos que dejen cajas vacías).
4. La 4ta campaña captura el resto de clientes elegibles (pon "reglas": []), idealmente como recordatorio suave para clientes de interés moderado por "Push app".
5. Asigna "WhatsApp" a los perfiles de mayor urgencia/valor (1 o 2 campañas) y "Push app" a los demás.
6. Reglas del "mensaje" al cliente:
   - Español de Perú, tuteo cercano y cordial (estilo app/billetera digital).
   - Push app: máximo 120 caracteres. WhatsApp: máximo 200 caracteres.
   - Termina con una invitación clara ("revísala aquí", "simula tu crédito").
   - NUNCA menciones probabilidades, modelos, "riesgo de fuga" ni que sabemos su deuda en otros bancos.
   - No inventes tasas, montos ni plazos específicos; usa "condiciones preferenciales" u "oferta preaprobada".
7. Devuelve ÚNICAMENTE el objeto JSON válido."""


def _call_gemini_json(
    prompt: str,
    system_prompt: str,
    api_key: str,
    model_name: str = "gemini-3.5-flash-lite",
    max_tokens: int = 1200,
) -> dict[str, Any] | None:
    """Invoca Gemini 3.5 Flash Lite (con fallback a 3.5 Flash) esperando respuesta JSON limpia."""
    if not api_key or not api_key.strip():
        return None

    for mdl in (model_name, "gemini-3.5-flash"):
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{mdl}:generateContent?key={api_key.strip()}"
        )
        body = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.30,
                "maxOutputTokens": max_tokens,
                "responseMimeType": "application/json",
            },
        }
        try:
            resp = requests.post(url, json=body, timeout=25)
            resp.raise_for_status()
            raw_text = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.IGNORECASE | re.DOTALL).strip()
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue
    return None


def _validar_plan_ia(parsed: dict[str, Any], model_name: str = "gemini-3.5-flash-lite") -> dict[str, Any] | None:
    """Valida estructura, nombres únicos, reglas ejecutables y límites de caracteres del plan generado por Gemini."""
    camps = parsed.get("campanas")
    if not isinstance(camps, list) or len(camps) != 4:
        return None

    seen_names: set[str] = set()
    clean_camps: list[dict[str, Any]] = []
    for idx, c in enumerate(camps):
        if not isinstance(c, dict):
            return None
        nombre = str(c.get("nombre", "")).strip()
        mensaje = str(c.get("mensaje", "")).strip().strip('"').strip("'")
        if not nombre or not mensaje:
            return None
        if nombre in seen_names:
            nombre = f"{nombre} ({idx + 1})"
        seen_names.add(nombre)

        canal = "WhatsApp" if str(c.get("canal", "")).lower().startswith("whats") else "Push app"
        max_c = 300 if canal == "WhatsApp" else 160
        if len(mensaje) > max_c:
            mensaje = mensaje[: max_c - 1].rstrip() + "…"

        raw_reglas = c.get("reglas", [])
        clean_reglas: list[dict[str, Any]] = []
        if isinstance(raw_reglas, list):
            for r in raw_reglas:
                if isinstance(r, dict) and r.get("col") in ALLOWED_COLS and r.get("op") in ALLOWED_OPS:
                    try:
                        clean_reglas.append({"col": str(r["col"]), "op": str(r["op"]), "val": float(r["val"])})
                    except Exception:
                        pass

        clean_camps.append(
            {
                "nombre": nombre,
                "segmento": str(c.get("segmento", "Perfil IA")).strip(),
                "color_pill": str(c.get("color_pill", "green")).strip().lower(),
                "canal": canal,
                "patron_detectado": str(c.get("patron_detectado", "")).strip(),
                "decision": str(c.get("decision", "")).strip(),
                "mensaje": mensaje,
                "reglas": [] if idx == 3 else clean_reglas,
                "origen": "Descubierto por IA (Gemini 3.5 Flash Lite)",
            }
        )

    try:
        umbral = float(parsed.get("umbral_baja_prob", 0.24))
    except Exception:
        umbral = 0.24

    raw_vinetas = parsed.get("resumen_vinetas", [])
    vinetas = [str(v).strip().lstrip("•-* ") for v in raw_vinetas if str(v).strip()] if isinstance(raw_vinetas, list) else []

    label_mdl = "Gemini 3.5 Flash" if model_name == "gemini-3.5-flash" else "Gemini 3.5 Flash Lite"
    return {
        "origen_analisis": f"Análisis IA ({label_mdl})",
        "resumen_cartera": str(parsed.get("resumen_cartera", "")).strip(),
        "resumen_intro": str(parsed.get("resumen_intro", "")).strip(),
        "resumen_vinetas": vinetas[:4],
        "resumen_cierre": str(parsed.get("resumen_cierre", "")).strip(),
        "umbral_baja_prob": umbral,
        "campanas": clean_camps,
    }


def descubrir_plan_campanas_ia(
    df: pd.DataFrame,
    api_key: str = "",
    model_name: str = "gemini-3.5-flash-lite",
) -> dict[str, Any]:
    """Envía el perfil estadístico de la cartera a Gemini para que descubra 4 patrones, reglas y campañas."""
    if not api_key or not api_key.strip():
        return plan_respaldo_cuantiles(df)

    perfil = construir_perfil_estadistico(df)
    prompt = (
        "Analiza este perfil estadístico real de la cartera bancaria y devuelve el plan JSON de 4 perfiles, "
        "sus reglas ejecutables y sus 4 decisiones/campañas digitales:\n"
        + json.dumps(perfil, ensure_ascii=False)
    )
    parsed = _call_gemini_json(prompt, SYSTEM_PROMPT_DESCUBRIMIENTO, api_key, model_name=model_name, max_tokens=1400)
    if parsed:
        valid = _validar_plan_ia(parsed, model_name=model_name)
        if valid:
            return valid
    return plan_respaldo_cuantiles(df)


def refinar_mensaje_con_ia(
    campana_info: dict[str, Any],
    mensaje_actual: str,
    instruccion_asesor: str,
    api_key: str,
    model_name: str = "gemini-3.5-flash-lite",
) -> tuple[str | None, str]:
    """Refina el mensaje de una campaña según el pedido del asesor en el diálogo de edición."""
    if not api_key or not api_key.strip():
        return None, "Ingresa tu API key de Gemini en la barra lateral para usar la edición asistida por IA."

    sys_edit = (
        "Eres un redactor de marketing digital para un banco peruano. "
        "Reescribe el mensaje siguiendo la instrucción del asesor comercial.\n"
        "Reglas obligatorias:\n"
        f"- Canal: {campana_info['canal']}. Máximo ESTRICTO de {campana_info['max_chars']} caracteres.\n"
        "- Español de Perú, claro y respetuoso. Nunca menciones probabilidades, modelos, riesgo de fuga ni datos de otras entidades.\n"
        "- No inventes tasas, montos ni plazos específicos.\n"
        'Devuelve solo JSON: {"mensaje": "..."}'
    )
    prompt = json.dumps(
        {
            "campana": campana_info["nombre"],
            "canal": campana_info["canal"],
            "patron": campana_info.get("patron_detectado", ""),
            "mensaje_actual": mensaje_actual,
            "instruccion_asesor": instruccion_asesor.strip(),
            "max_caracteres": int(campana_info["max_chars"]),
        },
        ensure_ascii=False,
    )
    parsed = _call_gemini_json(prompt, sys_edit, api_key, model_name=model_name, max_tokens=300)
    if parsed and parsed.get("mensaje"):
        nuevo = str(parsed["mensaje"]).strip().strip('"').strip("'")
        max_c = int(campana_info["max_chars"])
        if len(nuevo) > max_c:
            nuevo = nuevo[: max_c - 1].rstrip() + "…"
        return nuevo, f"Mensaje actualizado por {model_name}"
    return None, "No se pudo conectar con Gemini en este momento; puedes editar el texto manualmente."


def _resumen_perfil_lead(lead_info: dict[str, Any]) -> dict[str, Any]:
    """Prepara un perfil financiero compacto y seguro para el roleplay de WhatsApp."""
    def _num(key: str, default: float = 0.0) -> float:
        val = lead_info.get(key, default)
        try:
            if val is None or pd.isna(val):
                return default
            return round(float(val), 2)
        except Exception:
            return default

    return {
        "id_cliente": str(lead_info.get("ID_REGISTRO", "")),
        "campana_recibida": str(lead_info.get("CAMPANA", "")),
        "motivo_interes_inicial": str(lead_info.get("MOTIVO_INTERES", "")),
        "monto_estimado_soles": int(_num("MONTO_EST_SOLES", 10000)),
        "probabilidad_modelo_pct": round(_num("PROBABILIDAD", 0.35) * 100, 1),
        "sow_en_nuestro_banco_pct": _num("SOW_ENT", 50.0),
        "deuda_otras_entidades_soles": _num("DEUDA_OTRAS", 0.0),
        "avance_cuotas_pct": _num("AVANCE_CUOTAS", 0.0),
        "uso_tarjeta_soles": _num("USO_TARJETA", 0.0),
        "tasa_actual_pct": _num("TASA_ACTUAL", 0.0),
        "ingreso_mensual_soles": _num("INGRESO", 0.0),
        "senales_shap": [
            str(lead_info.get("RAZON_1", "")),
            str(lead_info.get("RAZON_2", "")),
            str(lead_info.get("RAZON_3", "")),
        ],
    }


def iniciar_chat_lead_ia(
    lead_info: dict[str, Any],
    mensaje_campana: str,
    api_key: str = "",
    model_name: str = "gemini-3.5-flash-lite",
) -> str:
    """Genera el primer mensaje realista del Lead caliente respondiendo a la campaña por WhatsApp."""
    perfil = _resumen_perfil_lead(lead_info)
    fallback = (
        f"Hola, acabo de ver su mensaje. Justo estaba buscando opciones porque "
        f"{perfil['motivo_interes_inicial'].lower()}. ¿Cómo sería la cuota para unos S/ {perfil['monto_estimado_soles']:,}?"
    ).replace(",", " ")

    if not api_key or not api_key.strip():
        return fallback

    sys_p = (
        "Eres un cliente bancario peruano (Lead caliente) respondiendo por WhatsApp al mensaje promocional que acabas de recibir del banco.\n"
        "Escribe UNA sola respuesta natural, breve (1 a 2 frases, estilo WhatsApp real de Perú) mostrando interés concreto coherente con tu situación financiera.\n"
        "Nunca menciones 'SHAP', 'modelo', 'SOW' ni términos técnicos; habla como una persona real.\n"
        'Devuelve solo JSON: {"respuesta": "..."}'
    )
    prompt = json.dumps(
        {"perfil_cliente": perfil, "mensaje_recibido_del_banco": mensaje_campana},
        ensure_ascii=False,
    )
    parsed = _call_gemini_json(prompt, sys_p, api_key, model_name=model_name, max_tokens=220)
    if parsed and parsed.get("respuesta"):
        return str(parsed["respuesta"]).strip()
    return fallback


def responder_como_cliente_ia(
    lead_info: dict[str, Any],
    historial: list[dict[str, str]],
    api_key: str = "",
    model_name: str = "gemini-3.5-flash-lite",
) -> dict[str, str]:
    """Simula en vivo la respuesta del Lead caliente por WhatsApp al último mensaje del asesor."""
    perfil = _resumen_perfil_lead(lead_info)
    turnos_cliente = sum(1 for m in historial if m.get("rol") == "cliente")

    if turnos_cliente >= 3:
        fb_resp = "Me parece súper clara la propuesta y la cuota me calza bien. Sí, avancemos con el desembolso hoy mismo, ¿qué confirmo?"
        fb_estado = "listo_para_cerrar"
    elif turnos_cliente == 2:
        fb_resp = "Suena bien, ¿el desembolso cae hoy mismo a mi cuenta y sin penalidad por prepago? Si es así, le damos."
        fb_estado = "interesado"
    else:
        fb_resp = "Gracias por responder rápido. ¿Más o menos en cuánto quedaría la cuota mensual y en cuántos meses conviene?"
        fb_estado = "explorando"

    if not api_key or not api_key.strip():
        return {"respuesta": fb_resp, "interes_cierre": fb_estado}

    sys_p = (
        "Eres un cliente peruano (Lead caliente) chateando por WhatsApp con un asesor comercial del banco.\n"
        "Reglas:\n"
        "- Responde al último mensaje del asesor de forma natural, breve (1 a 3 frases) y realista.\n"
        "- Si el asesor te dio claridad sobre beneficios/cuota/proceso, avanza progresivamente hacia aceptar el crédito (en 2 o 3 intercambios puedes decir que sí deseas avanzar con el desembolso).\n"
        "- Si aún tienes una duda típica (tasa, cuota, rapidez del abono, requisitos), pregúntala directo como en WhatsApp.\n"
        "- Nunca uses jerga técnica de analítica ni menciones modelos.\n"
        'Devuelve solo JSON: {"respuesta": "...", "interes_cierre": "explorando | interesado | listo_para_cerrar"}'
    )
    prompt = json.dumps(
        {"perfil_cliente": perfil, "conversacion_whatsapp": historial},
        ensure_ascii=False,
    )
    parsed = _call_gemini_json(prompt, sys_p, api_key, model_name=model_name, max_tokens=260)
    if parsed and parsed.get("respuesta"):
        estado = str(parsed.get("interes_cierre", fb_estado)).strip().lower()
        if estado not in {"explorando", "interesado", "listo_para_cerrar"}:
            estado = fb_estado
        return {"respuesta": str(parsed["respuesta"]).strip(), "interes_cierre": estado}
    return {"respuesta": fb_resp, "interes_cierre": fb_estado}


def sugerir_respuesta_asesor_ia(
    lead_info: dict[str, Any],
    historial: list[dict[str, str]],
    api_key: str = "",
    model_name: str = "gemini-3.5-flash-lite",
) -> str:
    """Copiloto IA del asesor comercial: sugiere la mejor respuesta de WhatsApp para cerrar al Lead caliente."""
    perfil = _resumen_perfil_lead(lead_info)
    monto_txt = f"S/ {perfil['monto_estimado_soles']:,}".replace(",", " ")
    fallback = (
        f"¡Perfecto! Por tu buen historial ya tienes preaprobada una propuesta referencial alrededor de {monto_txt} "
        f"con tasa preferencial y abono 100% digital en minutos, sin papeleos. "
        f"¿Te envío ahora mismo el enlace de simulación a 24 o 36 cuotas para cerrarlo hoy?"
    )

    if not api_key or not api_key.strip():
        return fallback

    sys_p = (
        "Eres el copiloto IA de un asesor comercial senior de un banco peruano atendiendo un Lead caliente por WhatsApp.\n"
        "Redacta la mejor respuesta siguiente del asesor para resolver dudas y acercar el cierre del crédito.\n"
        "Reglas:\n"
        "- Español de Perú, cordial, directo y empático (2 a 3 frases cortas, estilo WhatsApp).\n"
        "- Aprovecha el contexto real del cliente (campaña, monto estimado, perfil) SIN revelar nunca que usamos modelos de IA, probabilidades, SHAP ni que vemos su deuda en otros bancos (salvo que el cliente mismo lo haya mencionado en el chat).\n"
        "- Termina con una pregunta concreta que facilite el cierre (elegir plazo, confirmar envío de oferta o desembolso digital).\n"
        'Devuelve solo JSON: {"respuesta_asesor": "..."}'
    )
    prompt = json.dumps(
        {"perfil_cliente": perfil, "conversacion_whatsapp": historial},
        ensure_ascii=False,
    )
    parsed = _call_gemini_json(prompt, sys_p, api_key, model_name=model_name, max_tokens=280)
    if parsed and parsed.get("respuesta_asesor"):
        return str(parsed["respuesta_asesor"]).strip()
    return fallback

