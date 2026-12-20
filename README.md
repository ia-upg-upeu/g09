# COMPARACIÓN DE MODELOS DE MACHINE LEARNING Y DEEP LEARNING PARA LA PREDICCIÓN DEL PRODUCTO BRUTO INTERNO SECTORIAL DEL PERÚ

> **Plantilla del proyecto aplicado – Inteligencia Artificial (Especialización en Ciencia de Datos, UPeU).**
> Reemplacen todo lo que está entre `< >` y borren los bloques de instrucciones (las líneas que empiezan con `>`) a medida que completen cada sección.

| | |
|---|---|
| **Grupo** | G9 |
| **Integrantes** | Richard Fernández (@richardfernandezv-git) |
| **Cliente** | MEF |
| **Modalidad** | <texto / imagen / multimodal> |
| **Estado** | CP1 X · CP2 ☐ · Artículo ☐ · CP3 ☐ · CP4 ☐ · Final ☐ |

## 1. Problema y cliente (CP1)

#### ¿Qué problema real resuelven?
 
En el Perú, las decisiones de política económica y planificación empresarial necesitan información oportuna sobre la evolución de los sectores productivos.

Sin embargo, los pronósticos del PBI suelen concentrarse en el comportamiento agregado de la economía, lo que puede ocultar diferencias importantes entre sectores como:

- Agricultura.
- Pesca.
- Minería e hidrocarburos.
- Manufactura.
- Electricidad, gas y agua.
- Construcción.
- Comercio.
- Transporte y almacenamiento.
- Alojamiento y restaurantes.
- Telecomunicaciones.
- Servicios financieros.
- Otros servicios.

Por ejemplo, el crecimiento del PBI nacional podría coexistir con una contracción del sector manufacturero o pesquero. Por ello, disponer de pronósticos desagregados permitiría identificar anticipadamente estas diferencias.

Por lo tanto, el problema de investigación propuesto es: "La limitada disponibilidad de modelos predictivos comparativos que permitan pronosticar con precisión el comportamiento futuro del PBI de los diferentes sectores productivos del Perú, aprovechando información económica histórica y técnicas modernas de inteligencia artificial."

#### ¿Quién es el cliente o usuario?

Los clientes son el MEF, INEI, PRODUCE, MINEM, MIDAGRI, empresas privadas, investigadores y universidades.

#### ¿Por qué importa?

La investigación tiene cuatro aportes:
1. Económico: anticipar expansiones y contracciones de los sectores productivos.
2. Metodológico: comparar modelos estadísticos, ML, DL y Transformers bajo un mismo protocolo experimental.
3. Tecnológico: implementar un sistema automatizado de pronóstico económico.
4. Social: contribuir a una mejor planificación de políticas públicas y decisiones de inversión.

#### ¿Cómo sabremos que la solución funciona (métricas de éxito)?

Se recomienda utilizar dos grupos de métricas:
A. Métricas de precisión predictiva: MAE, RMSE, MAPE, sMAPE, MASE.
B. Métricas de utilidad del sistema: Capacidad de generar pronósticos para diferentes horizontes: 1, 3, 6 y 12 meses.

**PEAS del agente/aplicación**

| Desempeño | Entorno | Actuadores | Sensores |
|---|---|---|---|
| <métricas> | <dónde opera> | <qué produce> | <qué entradas recibe> |
| MAE, RMSE, MASE y sMAPE de los pronósticos. | Plataforma web del Observatorio Inteligente del PBI Sectorial del Perú. | Generación de pronósticos del PBI por sector económico. | Series históricas del PBI sectorial del BCRP. |
| Reducción del error predictivo respecto a modelos estadísticos tradicionales y línea base ingenua. | Entorno económico peruano: agricultura, pesca, minería, manufactura, construcción, comercio y servicios. | Presentación de gráficos de evolución histórica, pronósticos e intervalos de predicción. | Indicadores macroeconómicos: inflación, tipo de cambio, tasas de interés y PBI nacional. |
| Capacidad de generalización de los modelos en datos no utilizados durante el entrenamiento. | Bases de datos económicas, repositorios institucionales y servicios web de información estadística. | Selección y ejecución de modelos transformers y modelos fundacionales preentrenados.  | Variables rezagadas |
| Tiempo de respuesta y disponibilidad de la aplicación. | Usuarios: investigadores, economistas, funcionarios públicos, analistas y empresas privadas. | Comparación de modelos mediante tablas de métricas y generación de reportes. | Consultas de usuarios en lenguaje natural sobre el comportamiento del PBI sectorial. |
| Precisión y pertinencia de las respuestas del asistente inteligente. | Repositorio documental del BCRP. | Generación de respuestas mediante LLM y RAG, incluyendo referencias a documentos oficiales. | Informes técnicos, boletines estadísticos, reportes económicos y documentos oficiales indexados en la base vectorial. |
| Trazabilidad, confiabilidad y ausencia de fuga de información. | Infraestructura de procesamiento, almacenamiento y despliegue de modelos predictivos. | Recuperación de documentos, generación de explicaciones, alertas y recomendaciones analíticas. | Fecha de consulta, horizonte de pronóstico, sector seleccionado, parámetros de los modelos y resultados históricos de evaluación. |

#### Modelos Predictivos
A. Transformers especializados en series temporales: 
- Temporal Fusion Transformer (TFT) https://github.com/google-research/google-research/tree/master/tft
- Informer https://github.com/zhouhaoyi/Informer2020
- Autoformer https://github.com/thuml/Autoformer
- FEDformer https://github.com/MAZiqing/FEDformer
- PatchTST https://github.com/yuqinie98/PatchTST
- iTransformer https://github.com/thuml/iTransformer

B. Modelos fundacionales preentrenados: 
- TimesFM https://huggingface.co/google/timesfm-2.0-500m-pytorch
- Chronos https://huggingface.co/amazon/chronos-t5-small
- MOIRAI https://huggingface.co/Salesforce/moirai-1.0-R-small
- Lag-Llama https://huggingface.co/time-series-foundation-models/Lag-Llama
- Timer https://github.com/thuml/Large-Time-Series-Model
- MOMENT https://huggingface.co/AutonLab/MOMENT-1-large

#### Desarrollo del agente RAG como producto tecnológico
El agente debe consultar los pronósticos reales generados por los modelos y fundamentar sus explicaciones en documentos oficiales del INEI, BCRP y MEF.

## 2. Artículo científico base (CP1 · validado por el profesor)
> Referencia completa, enlace (DOI/arXiv) y, en 3–5 líneas, qué propone el artículo y qué parte se usará en el proyecto.

#### Artículo científico 1
- **Referencia 1:** Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2020). The M4 Competition: 100,000 time series and 61 forecasting methods. International Journal of Forecasting, 36(1), 54–74.
- **Enlace (DOI/arXiv):** 10.1016/j.ijforecast.2019.04.014
- **Idea central:** La investigación compara 61 métodos de pronóstico aplicados a 100 000 series temporales de diferentes frecuencias, incluyendo métodos estadísticos y técnicas de aprendizaje automático.
- **Qué reproducimos o adaptamos:** En lugar de evaluar series temporales de diferentes dominios, se utilizará las series económicas del PBI correspondientes a los sectores productivos del Perú.

#### Artículo científico 2
- **Referencia 2:** Ansari, A. F., et al. (2024). Chronos: Learning the Language of Time Series. Transactions on Machine Learning Research.
- **Enlace (DOI/arXiv):** https://www.amazon.science/publications/chronos-learning-the-language-of-time-series
- **Idea central:** Propone transformar los valores de las series temporales en tokens y utilizar arquitecturas Transformer preentrenadas para realizar pronósticos probabilísticos.
- **Qué reproducimos o adaptamos:** Evaluación de modelos preentrenados sin entrenamiento adicional, pronósticos zero-shot y evaluación de la transferencia de conocimiento hacia series económicas peruanas.

#### Artículo científico 3
- **Referencia 3:** Das, A., et al. (2024). A decoder-only foundation model for time-series forecasting. ICML 2024.
- **Enlace (DOI/arXiv):** https://arxiv.org/pdf/2310.10688
- **Idea central:** La investigación propone un modelo fundacional basado en Transformers, preentrenado con aproximadamente 100 mil millones de observaciones temporales. Su evaluación incluye pronósticos zero-shot.
- **Qué reproducimos o adaptamos:** Evaluar si un modelo preentrenado con series temporales de múltiples dominios puede generalizar a los indicadores económicos sectoriales del Perú.

#### Otras referencias
- **Hamiane y Ghanou (2026)** propusieron un modelo híbrido de Deep Learning basado en **Redes Neuronales Recurrentes (RNN) y Redes de Memoria a Largo Plazo (LSTM)** para la predicción trimestral del PIB de Marruecos, el cual superó a los modelos individuales según métricas como MSE, MAE, MAPE y R².

- **Kaya y Özkan (2025)** realizaron un estudio comparativo para evaluar la capacidad predictiva de los modelos tradicionales y algoritmos de Machine Learning en la estimación del PBI de Turquía durante el periodo 1991-2020. Los resultados evidenciaron que los modelos basados en Machine Learning superaron al enfoque tradicional, **destacando el modelo XGBoost como el modelo con mayor precisión predictiva.**

- **Mabrook y Redh (2025)** realizaron una comparación de diferentes técnicas de Machine Learning, Deep Learning y Transformer para estimar el Producto Interno Bruto de Irak. **Evaluaron modelos como LightGBM, Transformer, CatBoost, Temporal Fusion Transformer y Temporal Convolutional Network**, siendo el modelo LightGBM el que obtuvo el mejor rendimiento, alcanzando menores niveles de error.

## 3. Datos (CP2)
> Fuente, licencia, tamaño, partición (entrenamiento/validación/prueba), preprocesamiento y riesgos (privacidad, sesgos).
> **Los datos completos no van al repositorio**: dejen aquí el enlace y las instrucciones de descarga (ver `data/README.md`).

#### Fuente
La información del BCRP incluye PBI trimestral por actividad económica desde 2007. Link: https://estadisticas.bcrp.gob.pe/estadisticas/series/trimestrales/pbi-millones-de-soles-constantes-de-2007

#### Licencia
No existe restricciones de licencia.

#### Tamaño
Si se utiliza el periodo 2007-I a 2026-III, se tendría 79 observaciones trimestrales por cada serie sectorial. Con 8 actividades económicas sen tendría 632 registros.

### Partición (entrenamiento/validación/prueba)
Al tratarse de series temporales, no debe utilizarse una partición aleatoria convencional, se realiza una partición cronológica o secuencial. Por ejemplo:

- 65% => Entrenamiento 2007–2019
- 15% => Validación 2020–2022
- 20% => Prueba 2023–2026

### Preprocesamiento

1. Identificación de valores faltantes.
2. Tratamiento de valores atípicos, sin eliminar automáticamente las crisis económicas.
3. Verificación de cambios metodológicos y revisiones estadísticas.
4. Transformación logarítmica cuando corresponda.
5. Diferenciación para modelos que la requieran.
6. Estandarización de variables utilizando exclusivamente parámetros del entrenamiento.
7. Creación de variables rezagadas.
8. Creación de variables temporales y estacionales.

### Resgos (privacidad, sesgos)

- COVID-19	=> Analizarlo como periodo extraordinario, no eliminarlo automáticamente.
- Diferencias sectoriales	=> Evaluar los resultados por actividad económica.

## 4. Línea base (CP2)
> Modelo preentrenado elegido (enlace en Hugging Face u otro), cómo se evaluó sin ajuste y resultados.

| Modelo | RMSE | MAE | MAPE (%) | IEC | Observaciones |
|---|---|---|---|---|---|
| XGBoost |4727.80|3961.57|0.025843|0.756182|---|
| LightGBM |8931.02|8639.55|0.057228|0.763476|---|
| Catboost |3508.58|2636.95|0.017321|0.754091|---|
| LSTM |149357.09|149213.55|0.989211|0.874319|---|
| TCN |39408.64|38616.94|0.257209|0.801134|---|
| Transformer	|124053.89|123881.04|0.820948|0.862705|---|
| Informer |---|---|---|---|---|
| Chronos |---|---|---|---|---|
| Modelo base: RandomForest |4578.50|3464.24|0.022215|0.755306|---|

- **Transformer:** arquitectura de aprendizaje profundo basada en mecanismos de atención.
- **Informer:** arquitectura Transformer especializada en la predicción de series temporales de largo horizonte.
- **Chronos:** familia de modelos de pronóstico probabilístico preentrenados con grandes colecciones de series temporales.

## 5. Mejora sobre la línea base (CP3)
> Contribución de ajuste o mejora **acordada con el profesor**. No tiene que ser LoRA: puede ser ajuste fino (completo o eficiente), ingeniería de prompts, RAG, aumento o curaduría de datos, destilación, cambio de arquitectura u otra propuesta justificada. Describan qué hicieron, los parámetros principales y la comparación con la línea base. Detalles en `docs/experiments.md`.

- **Mejora acordada:** <descripción y fecha del acuerdo con el profesor>

| Modelo / versión | Métrica 1: IEC | Δ vs. línea base |
|---|---|---|
| Línea base | 0.756182 | 0 |
| Con la mejora | 0.862705 | -0.106523 |

Con la mejora, el indicador disminuyó en 0.106523 puntos respecto a la línea base.

## 6. Aplicación con LLM/VLM: RAG y/o agentes (CP4)
> Arquitectura (diagrama), componentes, herramientas del agente, fuente de documentos del RAG y ejemplos de uso.

```
usuario → app/ → recuperador (RAG) → LLM/VLM → respuesta
                   └→ herramientas del agente
```

### Arquitectura
La solución tendrá dos componentes principales:
1. Motor predictivo: ejecuta los modelos de ML y DL.
2. Asistente económico inteligente: utiliza RAG y un LLM para interpretar resultados y responder preguntas.

### Componentes
| Componente | Herramienta | 
|---|---|
| Interfaz web | Streamlit | |
| Procesamiento | Python, Pandas, NumPy | |
| Modelos predictivos | Statsmodels, Scikit-learn, PyTorch | |
| Modelos fundacionales | TimesFM, Chronos | |
| LLM | Modelo instructivo con capacidad de razonamiento | |
| Embeddings | Modelo de embeddings multilingüe | |
| Base vectorial | FAISS o Chroma | |
| RAG | LangChain o LlamaIndex | |

### Herramientas del agente

El agente debería contar con herramientas específicas:

- consultar_pbi() => Recuperar valores históricos del PBI.
- generar_pronostico()	=> Ejecutar el modelo predictivo seleccionado.
- comparar_modelos()	=> Comparar MAE, RMSE y MASE.
- analizar_sector()	=> Obtener el comportamiento de un sector.
- consultar_documentos()	=> Recuperar información mediante RAG.
- generar_grafico()	=> Construir gráficos de evolución y pronóstico.
- consultar_fuente()	=> Recuperar la referencia documental oficial.

### Fuente de documentos del RAG

El RAG debería utilizar documentos oficiales del INEI, BCRP, MEF, etc.

### Ejemplos de uso

- Ejemplo 1. Pronóstico económico
**¿Cuál será el comportamiento del sector manufactura durante los próximos cuatro trimestres?**
El sistema recupera los datos históricos, ejecuta los modelos seleccionados y presenta los pronósticos para los cuatro trimestres siguientes, junto con sus intervalos de predicción y errores históricos.
  
- Ejemplo 2. Comparación de modelos
**¿Qué modelo presentó menor error en el pronóstico del sector minería?**
El asistente consulta la tabla experimental y presenta el modelo con menor MAE y RMSE, junto con la diferencia porcentual respecto a la línea base.
    
- Ejemplo 3. Análisis económico
**¿Qué factores podrían explicar una desaceleración del sector construcción?**
El asistente recupera documentos del MEF, BCRP e INEI y presenta los factores documentados, diferenciando evidencia histórica, interpretación económica y resultados del modelo.

## 7. Resultados, riesgos y limitaciones (Final)
> Resultados finales, análisis de errores, riesgos éticos y de seguridad (privacidad, alucinaciones, sesgos) y limitaciones.

## 8. Cómo ejecutar
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # completar las variables (nunca subir .env)
python -m pytest             # pruebas rápidas
python app/app.py            # interfaz de demostración
```

## 9. Informe final (Final)
- Proyecto en Overleaf (enlace de lectura): <https://www.overleaf.com/read/...>
- PDF: `docs/report/final-report.pdf`

## 10. Créditos y licencias
> Modelos, bibliotecas, código de terceros y datos usados, con su licencia. Indiquen claramente qué desarrolló el grupo.

## 11. Bitácora de entregas
| Entrega | PR | Tag | Fecha |
|---|---|---|---|
| CP1 | #<n> | `cp1` | |
| CP2 | | `cp2` | |
| CP3 | | `cp3` | |
| CP4 | | `cp4` | |
| Final | | `final` | |
