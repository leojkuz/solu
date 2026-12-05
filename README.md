# CrediPulse IA · Campañas Personalizadas

MVP en Streamlit para **Data League 2026 (Reto 1)** que conecta un ensamble predictivo de propensión a crédito (`OOF ROC-AUC = 0.7274`) con un agente de IA (**Gemini 3.5 Flash Lite**) en un flujo de dos roles:

1. **👔 Gerente:** revisa el análisis en viñetas generado por IA sobre los 4 perfiles del mes, sus cortes y decisiones comerciales, y aprueba/edita las campañas.
2. **💼 Asesor comercial:** recibe únicamente las campañas aprobadas, ubica clientes con sus 3 razones TreeSHAP, envía mensajes digitales (WhatsApp / Push app), genera Leads calientes y simula el cierre en vivo por WhatsApp.

## Despliegue en Streamlit Cloud
- **Main file path:** `mvp/app.py`
- **Datos:** por privacidad y bases de la competencia, el repositorio no incluye filas de clientes. Sube `scores_sep.parquet` en el cargador de la barra lateral.
- **IA:** ingresa tu API Key de Gemini directamente en la barra lateral (o en *App Settings → Secrets* como `GEMINI_API_KEY`).
