import gradio as gr
import pandas as pd


def actualizar_slider(top_k):
    return (
        f"**Valor elegido:** `{int(top_k)}`  \n"
        f"El modelo devolverá las **{int(top_k)}** predicciones más probables."
    )


def actualizar_dropdown(modelo):
    info_modelos = {
        "google/mobilenet_v2_1.0_224": "Clasificación de imágenes en 1,000 categorías de ImageNet (~14 MB, ideal para CPU).",
        "Helsinki-NLP/opus-mt-en-es": "Traducción automática de inglés a español basada en arquitectura MarianMT.",
        "openai/whisper-small": "Transcripción de voz a texto multilingüe (~244M parámetros).",
    }
    return f"**Modelo seleccionado:** `{modelo}`  \n{info_modelos.get(modelo, '')}"


def actualizar_radio(modo):
    detalles = {
        "Rápido (CPU)": "Usa pesos cuantizados y menor tamaño de lote para responder rápido sin GPU.",
        "Preciso (GPU)": "Ejecuta el modelo completo en precisión flotante sobre tarjeta gráfica.",
        "Balanceado": "Equilibra velocidad y precisión para pruebas locales en laptop.",
    }
    return f"**Modo activo:** `{modo}`  \n{detalles[modo]}"


def actualizar_checkbox(pasos):
    if not pasos:
        return "**Pipeline vacío:** la imagen pasará sin transformaciones previas."
    lista = "\n".join(f"- {paso}" for paso in pasos)
    return f"**Pasos activos ({len(pasos)}):**\n{lista}"


def actualizar_color(hex_color):
    hex_limpio = (hex_color or "#000000").lstrip("#")
    if len(hex_limpio) == 6:
        r = int(hex_limpio[0:2], 16)
        g = int(hex_limpio[2:4], 16)
        b = int(hex_limpio[4:6], 16)
        rgb_txt = f"RGB({r}, {g}, {b})"
    else:
        rgb_txt = "Formato personalizado"
    return f"**Color seleccionado:** `{hex_color}` · `{rgb_txt}`"


REPORTES_MARKDOWN = {
    "Ficha del modelo": (
        "### Ficha técnica de MobileNetV2\n"
        "- **Tarea:** `image-classification`\n"
        "- **Parámetros:** ~3.5 millones\n"
        "- **Uso típico:** Clasificación ligera en tiempo real."
    ),
    "Tabla de métricas": (
        "### Comparativa de evaluación\n"
        "| Modelo | Top-1 (%) | Latencia (ms) |\n"
        "|---|---:|---:|\n"
        "| MobileNetV2 | 71.8 | 42 |\n"
        "| ResNet-50 | 76.1 | 115 |"
    ),
    "Estimación de memoria": (
        "### Memoria mínima en FP16\n"
        "Con 3.5 millones de parámetros a 2 bytes por parámetro:\n\n"
        "$$\\text{Memoria} = 3{,}500{,}000 \\times 2\\ \\text{bytes} \\approx 7\\ \\text{MB}$$"
    ),
}


def mostrar_markdown(clave):
    return REPORTES_MARKDOWN[clave]


RESPUESTAS_JSON = {
    "Clasificación de imagen": {
        "modelo": "google/mobilenet_v2_1.0_224",
        "tiempo_s": 0.08,
        "predicciones": [
            {"etiqueta": "beetle", "confianza": 0.784},
            {"etiqueta": "beach wagon", "confianza": 0.112},
            {"etiqueta": "convertible", "confianza": 0.041},
        ],
    },
    "Traducción EN -> ES": {
        "modelo": "Helsinki-NLP/opus-mt-en-es",
        "entrada": "tiger cat",
        "traduccion": "tigre gato",
        "tiempo_s": 0.21,
    },
    "Detección de objetos": {
        "modelo": "facebook/detr-resnet-50",
        "objetos": [
            {"clase": "car", "confianza": 0.98, "caja": [62, 180, 585, 420]}
        ],
    },
}


def mostrar_json(clave):
    return RESPUESTAS_JSON[clave]


EJEMPLOS_NER = {
    "Ejemplo 1 (Proyecto IA)": [
        ("En ", None),
        ("León", "LUGAR"),
        (", ", None),
        ("Raúl", "PERSONA"),
        (" probó el modelo ", None),
        ("MobileNetV2", "MODELO"),
        (" desarrollado por ", None),
        ("Google", "ORGANIZACIÓN"),
        (".", None),
    ],
    "Ejemplo 2 (Traducción)": [
        ("El traductor ", None),
        ("Opus-MT", "MODELO"),
        (" de ", None),
        ("Helsinki-NLP", "ORGANIZACIÓN"),
        (" se ejecutó en ", None),
        ("Hugging Face", "LUGAR"),
        (" para el curso de ", None),
        ("Dr. Arturo Navarro", "PERSONA"),
        (".", None),
    ],
}


def mostrar_ner(clave):
    return EJEMPLOS_NER[clave]


ESCENARIOS_BARPLOT = {
    "Volkswagen Vocho": pd.DataFrame(
        {
            "Etiqueta": ["beetle", "beach wagon", "convertible", "minivan", "sports car"],
            "Confianza (%)": [78.4, 11.2, 4.1, 2.3, 1.5],
        }
    ),
    "Gato atigrado": pd.DataFrame(
        {
            "Etiqueta": ["tabby", "tiger cat", "Egyptian cat", "lynx", "Persian cat"],
            "Confianza (%)": [54.2, 31.8, 9.5, 2.1, 0.9],
        }
    ),
    "Taza de café": pd.DataFrame(
        {
            "Etiqueta": ["coffee mug", "cup", "espresso", "teapot", "pitcher"],
            "Confianza (%)": [68.9, 19.4, 7.6, 2.0, 0.8],
        }
    ),
}


def mostrar_barplot(escenario):
    return ESCENARIOS_BARPLOT[escenario]


TABLA_INICIAL = pd.DataFrame(
    {
        "Archivo": ["carro.jpg", "gato.jpg", "taza.jpg", "perro.jpg"],
        "Etiqueta": ["beetle", "tabby", "coffee mug", "golden retriever"],
        "Confianza (%)": [78.4, 54.2, 68.9, 89.5],
        "Acertó": ["Sí", "Sí", "Sí", "Sí"],
    }
)


def procesar_dataframe(df):
    if df is None or len(df) == 0:
        return df, "**Sin registros en la tabla.**"
    copia = df.copy()
    copia["Confianza (%)"] = pd.to_numeric(copia["Confianza (%)"], errors="coerce").fillna(0.0)
    copia = copia.sort_values(by="Confianza (%)", ascending=False).reset_index(drop=True)
    promedio = copia["Confianza (%)"].mean()
    aciertos = (copia["Acertó"].astype(str).str.strip().str.lower() == "sí").sum()
    resumen = (
        f"**Filas ordenadas por confianza:** {len(copia)} · "
        f"**Confianza promedio:** {promedio:.1f}% · "
        f"**Aciertos marcados:** {aciertos}/{len(copia)}"
    )
    return copia, resumen


with gr.Blocks(title="Catálogo de 10 componentes de Gradio 6") as demo:
    gr.Markdown(
        "# Catálogo de 10 componentes de Gradio 6\n"
        "Demostración interactiva de **10 componentes distintos** (sin usar `gr.Image`, `gr.Label` ni `gr.Textbox`): "
        "5 de entrada, 4 de salida y 1 de entrada/salida."
    )

    with gr.Tabs():
        with gr.Tab("1. Slider"):
            gr.Markdown("**Tipo:** Entrada · Permite elegir un valor numérico continuo o discreto deslizando una barra.")
            slider_in = gr.Slider(1, 10, value=3, step=1, label="Top k")
            slider_out = gr.Markdown(actualizar_slider(3))
            slider_in.change(actualizar_slider, inputs=slider_in, outputs=slider_out)

        with gr.Tab("2. Dropdown"):
            gr.Markdown("**Tipo:** Entrada · Muestra una lista desplegable para seleccionar una opción entre varias.")
            drop_in = gr.Dropdown(
                choices=[
                    "google/mobilenet_v2_1.0_224",
                    "Helsinki-NLP/opus-mt-en-es",
                    "openai/whisper-small",
                ],
                value="google/mobilenet_v2_1.0_224",
                label="Modelo de IA",
            )
            drop_out = gr.Markdown(actualizar_dropdown("google/mobilenet_v2_1.0_224"))
            drop_in.change(actualizar_dropdown, inputs=drop_in, outputs=drop_out)

        with gr.Tab("3. Radio"):
            gr.Markdown("**Tipo:** Entrada · Permite escoger exactamente una opción visible mediante botones excluyentes.")
            radio_in = gr.Radio(
                choices=["Rápido (CPU)", "Preciso (GPU)", "Balanceado"],
                value="Balanceado",
                label="Modo de inferencia",
            )
            radio_out = gr.Markdown(actualizar_radio("Balanceado"))
            radio_in.change(actualizar_radio, inputs=radio_in, outputs=radio_out)

        with gr.Tab("4. CheckboxGroup"):
            gr.Markdown("**Tipo:** Entrada · Permite marcar cero, una o varias opciones al mismo tiempo.")
            chk_in = gr.CheckboxGroup(
                choices=[
                    "Normalizar brillo",
                    "Recortar bordes",
                    "Quitar fondo",
                    "Aumentar contraste",
                ],
                value=["Normalizar brillo"],
                label="Pasos de preprocesamiento",
            )
            chk_out = gr.Markdown(actualizar_checkbox(["Normalizar brillo"]))
            chk_in.change(actualizar_checkbox, inputs=chk_in, outputs=chk_out)

        with gr.Tab("5. ColorPicker"):
            gr.Markdown("**Tipo:** Entrada · Abre un selector visual para elegir un color en código hexadecimal.")
            color_in = gr.ColorPicker(value="#2A9D8F", label="Color de máscara o etiqueta")
            color_out = gr.Markdown(actualizar_color("#2A9D8F"))
            color_in.change(actualizar_color, inputs=color_in, outputs=color_out)

        with gr.Tab("6. Markdown"):
            gr.Markdown("**Tipo:** Salida · Renderiza texto enriquecido con encabezados, listas, tablas y fórmulas LaTeX.")
            md_selector = gr.Radio(
                choices=list(REPORTES_MARKDOWN.keys()),
                value="Ficha del modelo",
                label="Reporte a mostrar",
            )
            md_out = gr.Markdown(REPORTES_MARKDOWN["Ficha del modelo"], container=True, padding=True)
            md_selector.change(mostrar_markdown, inputs=md_selector, outputs=md_out)

        with gr.Tab("7. JSON"):
            gr.Markdown("**Tipo:** Salida · Presenta diccionarios y arreglos JSON con nodos colapsables y resaltado.")
            json_selector = gr.Dropdown(
                choices=list(RESPUESTAS_JSON.keys()),
                value="Clasificación de imagen",
                label="Respuesta simulada de API",
            )
            json_out = gr.JSON(value=RESPUESTAS_JSON["Clasificación de imagen"], label="Salida JSON", open=True)
            json_selector.change(mostrar_json, inputs=json_selector, outputs=json_out)

        with gr.Tab("8. HighlightedText"):
            gr.Markdown("**Tipo:** Salida · Resalta segmentos de texto con colores y categorías (útil en NER o sentimiento).")
            ner_selector = gr.Radio(
                choices=list(EJEMPLOS_NER.keys()),
                value="Ejemplo 1 (Proyecto IA)",
                label="Oración de prueba",
            )
            ner_out = gr.HighlightedText(
                value=EJEMPLOS_NER["Ejemplo 1 (Proyecto IA)"],
                label="Entidades reconocidas",
                color_map={
                    "PERSONA": "blue",
                    "LUGAR": "green",
                    "MODELO": "purple",
                    "ORGANIZACIÓN": "orange",
                },
                show_legend=True,
            )
            ner_selector.change(mostrar_ner, inputs=ner_selector, outputs=ner_out)

        with gr.Tab("9. BarPlot"):
            gr.Markdown("**Tipo:** Salida · Genera gráficas de barras interactivas a partir de un DataFrame.")
            bar_selector = gr.Dropdown(
                choices=list(ESCENARIOS_BARPLOT.keys()),
                value="Volkswagen Vocho",
                label="Escenario de clasificación",
            )
            bar_out = gr.BarPlot(
                value=ESCENARIOS_BARPLOT["Volkswagen Vocho"],
                x="Etiqueta",
                y="Confianza (%)",
                title="Top-5 predicciones de MobileNetV2",
                y_lim=[0, 100],
                height=320,
            )
            bar_selector.change(mostrar_barplot, inputs=bar_selector, outputs=bar_out)

        with gr.Tab("10. Dataframe"):
            gr.Markdown(
                "**Tipo:** Entrada y salida · Permite editar datos en formato de tabla (entrada) y devolver resultados tabulares actualizados (salida)."
            )
            df_comp = gr.Dataframe(
                value=TABLA_INICIAL,
                headers=["Archivo", "Etiqueta", "Confianza (%)", "Acertó"],
                datatype=["str", "str", "number", "str"],
                interactive=True,
                label="Registro editable de predicciones",
            )
            btn_ordenar = gr.Button("Ordenar por confianza y calcular métricas")
            df_resumen = gr.Markdown("Edita cualquier celda y presiona el botón para recalcular.")
            btn_ordenar.click(procesar_dataframe, inputs=df_comp, outputs=[df_comp, df_resumen])


if __name__ == "__main__":
    demo.launch()
