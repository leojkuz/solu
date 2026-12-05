# CrediPulse IA · Campañas Personalizadas de Crédito

Solución desarrollada para **Data League 2026 — Reto 1 (*Anticipa quién tomará un crédito*)**.

---

## 1. Contexto general

Una entidad financiera administra **~68 000 clientes** con crédito activo; cada mes, cerca del **19 %** desembolsa un crédito de consumo en alguna entidad del sistema financiero, y gran parte se fuga a la competencia.

**CrediPulse IA** convierte las probabilidades calibradas de un ensamble predictivo multietapa (**OOF ROC-AUC = 0.7274**, **Gini = 0.4549** en 5-fold `GroupKFold` por cliente sobre 204 205 registros reales sin fuga temporal) en un flujo operativo completo en **Streamlit** con **Gemini 3.5 Flash Lite** dividido en dos roles:

1. **👔 Gerente Comercial (*Campañas personalizadas*):** recibe un resumen ejecutivo en viñetas generado por IA sobre los datos del mes, donde el agente detecta **4 perfiles específicos de clientes**, propone **4 reglas de corte ejecutables** y sugiere **4 acciones comerciales fundamentadas**. El gerente decide qué campañas aprobar, editar o revocar (sin enviar mensajes directamente).
2. **💼 Asesor Comercial (*Envíos, Cierre y WhatsApp*):** recibe únicamente las campañas aprobadas por Gerencia en tres módulos:
   - **📤 Envío de mensajes:** consulta cuántos clientes impacta cada campaña, ubica clientes individuales con sus **3 señales reales de TreeSHAP** y dispara envíos por WhatsApp o Push app.
   - **🔥 Cierre · Leads calientes:** simula el embudo de apertura y respuestas ponderado por la probabilidad real del modelo para priorizar Leads calientes.
   - **💬 Simulación WhatsApp:** chat en vivo con **Gemini 3.5 Flash Lite** donde el asesor negocia con cualquier Lead caliente (con ficha real + copiloto IA de respuesta) hasta registrar el desembolso.

### Ventaja comprobada frente a reglas tradicionales
Al contactar solo al **Top 20 %** de clientes priorizados por el modelo:
- **Nuestro modelo predictivo:** captura el **42.0 %** de todos los créditos del mes (`39.0 %` de conversión real).
- **Regla típica (uso de tarjeta):** captura **37.8 %** (`35.1 %` de conversión).
- **Regla bancaria clásica (avance de cuotas):** captura **22.8 %** (`21.2 %` de conversión).
- **Selección al azar:** captura **20.0 %** (`18.6 %` de conversión).

---

## 2. Estructura del repositorio (qué contiene cada carpeta y archivo)

```text
solu/
├── .streamlit/
│   └── config.toml                 # Tema oscuro y colores corporativos de la interfaz Streamlit.
├── mvp/                            # Aplicación web interactiva (Streamlit + Agente IA).
│   ├── __init__.py                 # Inicializador del paquete del MVP.
│   ├── app.py                      # Interfaz principal (roles Gerente y Asesor, envíos, leads, WhatsApp y gráficos de eficiencia).
│   ├── agente.py                   # Integración con Gemini 3.5 Flash Lite: descubrimiento de 4 perfiles/reglas, edición de copy y simulación de WhatsApp (+ respaldos).
│   ├── campanas.py                 # Perfil estadístico agregado (cero PII), ejecución determinista de las reglas IA y simulador del embudo de Leads calientes.
│   ├── datos.py                    # Carga y normalización de la cartera (.parquet/.csv) y persistencia ligera de aprobaciones.
│   ├── prepare_mvp_data.py         # Genera artefactos del ensamble y tablas de validación (`oof_deciles`, `oof_gain_curve`, `portfolio_sep`).
│   ├── build_scores_sep.py         # Construye el archivo ligero `scores_sep.parquet` (~2 MB) con probabilidades, 7 variables financieras y 3 razones TreeSHAP.
│   └── artifacts/                  # Solo tablas agregadas de validación (0 filas de clientes reales).
│       ├── oof_deciles.parquet     # Tasa real vs probabilidad predicha y lift por decil (D10 → D1).
│       └── oof_gain_curve.parquet  # Curva de ganancia acumulada (100 puntos) comparando el modelo frente a reglas clásicas y azar.
├── src/                            # Pipeline reproducible de entrenamiento y validación del modelo predictivo.
│   ├── __init__.py                 # Inicializador del paquete de modelado.
│   ├── config.py                   # Rutas, semillas y parámetros globales del pipeline.
│   ├── features.py                 # Ingeniería de variables (ratios financieros, señales de fuga, uso de tarjetas, historial RCC).
│   ├── train.py                    # Entrenamiento 5-fold GroupKFold sin fuga temporal y manejo de la anomalía de julio (peso quirúrgico 0.10).
│   └── replicate_v2.py             # Script end-to-end para reproducir el ensamble de 7 modelos (3 LightGBM + 2 XGBoost + Regresión Logística + MLP) y generar el envío oficial.
├── requirements.txt                # Dependencias ligeras para ejecutar el MVP en Streamlit Cloud.
├── .gitignore                      # Bloquea secretos (.streamlit/secrets.toml) y bases de clientes para evitar fugas.
└── README.md                       # Documentación general, estructura y guía de uso.
```

---

## 3. Cómo ejecutar y usar la aplicación

### Opción A — Acceso directo en la nube (Streamlit Cloud)
La forma más rápida es abrir directamente el enlace desplegado de la aplicación (`Main file path: mvp/app.py`). No requiere instalación local.

Una vez dentro de la aplicación, en la **barra lateral izquierda**:
1. **Base de clientes (`.parquet` o `.csv`):** sube el archivo de cartera puntuada (`scores_sep.parquet`, ~2 MB, 68 248 clientes).
   - *Por cumplimiento estricto de las Bases Oficiales (Secc. 05 y 12), este repositorio público **no incluye ninguna fila de datos de clientes**.*
   - **Columnas esperadas en el archivo cargado:** `ID_REGISTRO`, `PROBABILIDAD` (o `score`), `PASA_FILTRO_RIESGO` (o `alerta_riesgo`), las variables financieras numéricas (`SOW_ENT`, `DEUDA_OTRAS`, `AVANCE_CUOTAS`, `USO_TARJETA`, `TASA_ACTUAL`, `INGRESO`, `RATIOSALDO_3M`) y las 3 razones individuales (`RAZON_1`, `RAZON_2`, `RAZON_3`).
2. **Motor de IA (Gemini 3.5 Flash Lite):** elige el modelo y pega tu **API Key de Gemini** en el campo protegido de la barra lateral (o configúrala en *Streamlit Cloud → App Settings → Secrets* como `GEMINI_API_KEY`). La clave solo vive en memoria durante la sesión y nunca se guarda en el repositorio. Si se deja vacía, la app funciona igualmente en modo respaldo determinista.

### Opción B — Ejecución local
```bash
pip install -r requirements.txt
streamlit run mvp/app.py
```

### Reproducción completa desde los CSV oficiales (`scores_sep.parquet` + submission Kaggle)
Coloca los archivos oficiales de la competencia (`entrenamiento.csv`, `prueba.csv`, `plantilla_envio.csv`) en una carpeta local `data/` (excluida de Git) e instala las librerías de modelado (`lightgbm`, `xgboost`, `scikit-learn`, `polars`, `scipy`):
```bash
python src/replicate_v2.py       # 1. Entrena el ensamble de 7 modelos y genera la submission oficial
python mvp/prepare_mvp_data.py   # 2. Construye los artefactos de validación y el booster de septiembre
python mvp/build_scores_sep.py   # 3. Genera mvp/artifacts/scores_sep.parquet (~2 MB) listo para subir a la app
```

---

## 4. Gobernanza, uso responsable de IA y límites

- **Cero invención de números:** Gemini recibe únicamente agregados estadísticos (cuantiles y conteos agregados, **cero PII ni filas individuales**) para proponer los 4 perfiles, cortes y textos; Python ejecuta esas reglas de forma 100 % determinista sobre la base real para calcular clientes y créditos esperados.
- **Supervisión humana obligatoria (*human-in-the-loop*):** ningún mensaje se dispara automáticamente; el Gerente debe revisar y aprobar cada campaña antes de habilitarla al equipo de Asesores.
- **Protección de cartera:** clientes con atrasos o calificación RCC no normal y clientes con baja propensión se excluyen automáticamente antes de cualquier oferta.
- **Límites transparentes:** los módulos de *Leads calientes* y *Simulación WhatsApp* son simulaciones demostrativas (ponderadas por la probabilidad real del modelo), ya que la base histórica no contiene logs reales de respuesta o chat. Para llevarlo a producción se integraría vía API con el CRM bancario, WhatsApp Business API y un reentrenamiento mensual monitoreando estabilidad (PSI).
