from time import perf_counter

import gradio as gr
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

MODELO_VISION = "google/mobilenet_v2_1.0_224"
MODELO_TRADUCTOR = "Helsinki-NLP/opus-mt-en-es"

clasificador = pipeline("image-classification", model=MODELO_VISION)
tokenizador_es = AutoTokenizer.from_pretrained(MODELO_TRADUCTOR)
traductor_es = AutoModelForSeq2SeqLM.from_pretrained(MODELO_TRADUCTOR)


def traducir_en_es(texto: str) -> str:
    """Traduce una etiqueta corta de inglés a español con Opus-MT."""
    entradas = tokenizador_es(texto, return_tensors="pt")
    salida = traductor_es.generate(**entradas, max_new_tokens=40)
    return tokenizador_es.decode(salida[0], skip_special_tokens=True)


def clasificar_y_traducir(imagen):
    if imagen is None:
        return {}, "Sube o selecciona una imagen.", "0.00 s"

    inicio = perf_counter()
    resultados = clasificador(imagen, top_k=3)
    etiquetas_en = {r["label"]: r["score"] for r in resultados}

    etiqueta_principal_en = resultados[0]["label"].split(",")[0].strip()
    etiqueta_es = traducir_en_es(etiqueta_principal_en)
    duracion = perf_counter() - inicio

    salida_es = f"{etiqueta_es} (en inglés: {etiqueta_principal_en})"
    return etiquetas_en, salida_es, f"{duracion:.2f} s"


app = gr.Interface(
    fn=clasificar_y_traducir,
    inputs=gr.Image(type="pil", label="Imagen"),
    outputs=[
        gr.Label(num_top_classes=3, label="Clasificación en inglés (MobileNetV2)"),
        gr.Textbox(label="Etiqueta más probable en español (Opus-MT)"),
        gr.Textbox(label="Tiempo total (clasificación + traducción)"),
    ],
    title="¿Qué hay en la foto? (Inglés y Español)",
    description=(
        "Clasifica imágenes con `google/mobilenet_v2_1.0_224` y traduce la etiqueta "
        "más probable al español usando `Helsinki-NLP/opus-mt-en-es`."
    ),
    examples=[["ejemplos/carro.jpg"]],
    cache_examples=False,
)


if __name__ == "__main__":
    app.launch()
