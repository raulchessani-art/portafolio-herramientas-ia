# Actividad 2 · Parcial III · Opción B: Dos modelos en una app

Extensión de la app de la Práctica 7 (`google/mobilenet_v2_1.0_224`) que integra un segundo modelo (`Helsinki-NLP/opus-mt-en-es`) usando `AutoTokenizer` y `AutoModelForSeq2SeqLM` para mostrar la etiqueta más probable **también en español**.

## Cómo se corre

1. Activa tu entorno virtual (o crea uno nuevo) e instala las dependencias, incluyendo `sentencepiece` que requiere el tokenizador de MarianMT:

```bash
cd extra-parcial-3
pip install -r requirements.txt
python app.py
```

2. Abre el enlace local que muestra Gradio (por ejemplo `http://127.0.0.1:7860`). La primera vez tardará unos momentos en descargar `Helsinki-NLP/opus-mt-en-es`; después cada traducción toma menos de medio segundo en CPU.

## Evidencia (etiqueta en inglés y en español)

![Captura de la app mostrando la etiqueta en inglés y su traducción al español](captura.png)

## Modelos utilizados

| Modelo | Identificador | Tarea (`pipeline_tag`) | Licencia |
|---|---|---|---|
| Clasificador de imágenes | [`google/mobilenet_v2_1.0_224`](https://huggingface.co/google/mobilenet_v2_1.0_224) | `image-classification` | `other` (ficha en Hugging Face) |
| Traductor inglés → español | [`Helsinki-NLP/opus-mt-en-es`](https://huggingface.co/Helsinki-NLP/opus-mt-en-es) | `translation` | `apache-2.0` |

## Tres traducciones que salieron mal y por qué

Al probar etiquetas reales de ImageNet con `Helsinki-NLP/opus-mt-en-es` se observaron los siguientes errores:

1. **`tiger cat` → `tigre gato`**
   - **Por qué ocurrió:** El modelo realizó una traducción literal palabra por palabra respetando el orden sintáctico del inglés (modificador + sustantivo) en lugar de reordenarlo al español como *«gato atigrado»*. Como las etiquetas de ImageNet son frases nominales sueltas sin verbo ni contexto gramatical, el traductor pierde pistas sintácticas que normalmente usa al traducir oraciones completas.

2. **`beach wagon` → `vagón de playa`** *(observado al clasificar `ejemplos/carro.jpg`)*
   - **Por qué ocurrió:** En el vocabulario de ImageNet (inglés estadounidense), *beach wagon* es un sinónimo de *station wagon* (vagoneta o camioneta familiar). Sin contexto automovilístico ni acceso a la imagen, el modelo eligió la acepción literal y más común de *wagon* («vagón»), produciendo «vagón de playa» en lugar de «vagoneta» o «camioneta familiar».

3. **`tabby` → `tabby`** *(y de forma similar `golden retriever` → `Retriever dorado`)*
   - **Por qué ocurrió:** Al recibir la palabra aislada `tabby` (sin *cat* al lado), el modelo la trató como un extranjerismo o nombre propio poco frecuente en español y la copió sin traducir en vez de devolver *«gato atigrado»*. De manera parecida, en `golden retriever` tradujo solo el adjetivo (`dorado`) y dejó `Retriever` en inglés, rompiendo una expresión compuesta que en español suele conservarse completa.
