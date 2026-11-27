# Actividad 1 · Parcial II · Diez componentes de Gradio

Catálogo interactivo en Gradio 6 (`app.py`) que muestra **diez componentes distintos** en funcionamiento, organizados con `gr.Blocks` y una pestaña (`gr.Tab`) por componente. Ninguno repite `gr.Image`, `gr.Label` ni `gr.Textbox`.

- **Formato elegido:** App catálogo (`app.py` + `requirements.txt` + capturas por pestaña en `capturas/`).
- **Balance entrada/salida:** 5 componentes de entrada, 4 de salida y 1 de entrada/salida.

## Tabla de componentes

| # | Componente | Entrada o salida | Para qué sirve | En qué proyecto de IA lo usarías | Ejemplo de código |
|---|---|---|---|---|---|
| 1 | `gr.Slider` | Entrada | Elegir un número deslizando una barra dentro de un rango | Ajustar cuántas respuestas (`top_k`) o temperatura usa un modelo | `gr.Slider(1, 10, value=3, step=1, label="Top k")` |
| 2 | `gr.Dropdown` | Entrada | Seleccionar una opción desde una lista desplegable | Escoger qué modelo o idioma usar antes de ejecutar la inferencia | `gr.Dropdown(choices=["MobileNetV2", "Opus-MT"], label="Modelo")` |
| 3 | `gr.Radio` | Entrada | Elegir exactamente una opción visible entre botones excluyentes | Seleccionar el modo de ejecución (CPU rápido, GPU preciso o balanceado) | `gr.Radio(["Rápido (CPU)", "Preciso (GPU)"], label="Modo")` |
| 4 | `gr.CheckboxGroup` | Entrada | Marcar cero, una o varias opciones al mismo tiempo | Activar filtros de preprocesamiento de imagen antes de clasificar | `gr.CheckboxGroup(["Normalizar brillo", "Recortar"], label="Pasos")` |
| 5 | `gr.ColorPicker` | Entrada | Elegir un color visualmente y obtener su código hexadecimal | Definir el color de máscara o resaltado en un editor o detector | `gr.ColorPicker(value="#2A9D8F", label="Color")` |
| 6 | `gr.Markdown` | Salida | Mostrar texto formateado con títulos, listas, tablas y fórmulas | Presentar fichas técnicas, métricas o explicaciones de un modelo | `gr.Markdown("### Resultados del modelo")` |
| 7 | `gr.JSON` | Salida | Mostrar diccionarios o listas estructuradas con nodos colapsables | Inspeccionar la respuesta cruda en JSON de una API o modelo | `gr.JSON(value={"etiqueta": "beetle", "score": 0.78}, open=True)` |
| 8 | `gr.HighlightedText` | Salida | Resaltar fragmentos de texto con colores y etiquetas de categoría | Visualizar entidades reconocidas (NER) o análisis de sentimiento | `gr.HighlightedText([("León", "LUGAR")], show_legend=True)` |
| 9 | `gr.BarPlot` | Salida | Dibujar una gráfica de barras interactiva desde un DataFrame | Graficar las probabilidades Top-5 devueltas por un clasificador | `gr.BarPlot(df, x="Etiqueta", y="Confianza (%)")` |
| 10 | `gr.Dataframe` | Entrada y salida | Editar y mostrar datos tabulares en filas y columnas | Cargar un lote de resultados, editarlos y recalcular métricas | `gr.Dataframe(value=df, interactive=True, label="Predicciones")` |

## Cómo ejecutar la app

```bash
cd extra-parcial-2
pip install -r requirements.txt
python app.py
```

Luego abre en tu navegador la dirección local que imprime Gradio (por defecto `http://127.0.0.1:7860`).

## Capturas de cada pestaña

| Pestaña 1 (`gr.Slider`) | Pestaña 2 (`gr.Dropdown`) |
|---|---|
| ![gr.Slider](capturas/01_slider.png) | ![gr.Dropdown](capturas/02_dropdown.png) |

| Pestaña 3 (`gr.Radio`) | Pestaña 4 (`gr.CheckboxGroup`) |
|---|---|
| ![gr.Radio](capturas/03_radio.png) | ![gr.CheckboxGroup](capturas/04_checkboxgroup.png) |

| Pestaña 5 (`gr.ColorPicker`) | Pestaña 6 (`gr.Markdown`) |
|---|---|
| ![gr.ColorPicker](capturas/05_colorpicker.png) | ![gr.Markdown](capturas/06_markdown.png) |

| Pestaña 7 (`gr.JSON`) | Pestaña 8 (`gr.HighlightedText`) |
|---|---|
| ![gr.JSON](capturas/07_json.png) | ![gr.HighlightedText](capturas/08_highlightedtext.png) |

| Pestaña 9 (`gr.BarPlot`) | Pestaña 10 (`gr.Dataframe`) |
|---|---|
| ![gr.BarPlot](capturas/09_barplot.png) | ![gr.Dataframe](capturas/10_dataframe.png) |
