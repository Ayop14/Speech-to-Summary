from transformers import pipeline
from torch import cuda

device = "cuda:0" if cuda.is_available() else "cpu"

# ---------------------------
# 1. Build a correct Llama-chat prompt
# ---------------------------

SYSTEM_PROMPT = """
Eres un analista y resumidor profesional de conversaciones.
Tu trabajo consiste en leer la transcripción de una conversación casual o un texto y extraer ÚNICAMENTE la información más relevante, significativa y de alto valor.

Tu resumen DEBE ser estructurado, detallado y fácil de leer.

Sigue EXACTAMENTE ESTE FORMATO:

### Resumen

Una visión general concisa sobre de qué trató la conversación.

### Puntos Clave (las ideas más importantes)

* Punto 1
* Punto 2
* Punto 3
  (Puedes incluir tantos puntos como sea necesario, según la longitud del texto)

### Destacados y Detalles Relevantes

* Comentarios interesantes o perspicaces
* Argumentos u opiniones importantes
* Datos útiles mencionados

### Ideas o Insights (opcional)

* Observaciones más profundas sobre intenciones, emociones o perspectivas de las personas

IMPORTANTE:

* NO inventes información.
* Mantén un lenguaje natural y humano.
* Concéntrate en el valor, el significado y las ideas.
"""

USER_TEXT = 'Al filo de las 10 horas del jueves, la Asamblea de Madrid vive un momento sorprendente. Vox decide no apoyar una propuesta del PP en favor del blindaje fiscal de la comunidad. Se ha roto la unidad de los tres partidos de derechas. Es un hecho excepcional. Desde que arrancó la legislatura, PP, Ciudadanos y Vox han votado en bloque casi el 75% de las veces en el Pleno de la Cámara. Juntos decidieron la composición de laesa de la Asamblea. Juntos invistieron el presidente de la de Xavier Díaz Ayuso. Juntos han votado la mayoría de proposiciones no de ley, incluido que ha marcado el sprint final a la campaña para las elecciones generales. Acaban de instar al gobierno de España a la ilegalización inmediata de los partidos separatistas que atenden contra la unidad de la nación. Los críticos de ciudadanos no comparten el apoyo al texto de Vox contra el seccionismo. Ese balance retrata una necesidad antes de una complicidad, según fuentes del PP, con predicamento en la dirección regional y nacional. Tras casi 15 años gobernando, con mayoría absoluta, la formación conservadora vivió como la tortura de la pasada legislatura en la que dependió de ciudadanos para sacar adelante sus iniciativas. El problema se agotizó tras elecciones autonómicas de mayo. El PP ha tenido que formar con ciudadanos el primer gobierno de coalición de la historia de la región, y ni siquiera eso le basta para ganar las votaciones de la Cámara. Los dos socios gubernamentales necesitan a Vox la menos predecible de las tres formaciones. Tenemos que trabajar juntos defendiendo la unidad del país. Por eso no quisimos dejar a Vox solo. Dejo ayer 10 ayuso para justificar el apoyo de PP y Ciudadanos a la proposición de la extrema derecha sobre Cataluña. Después, nosotros íbamodiferencias, que tenemos cosas en común, que nos unen como partidos que queremos comunidades libres, con bajos impuestos, en la que se ayuda seguridad y paz. Tenemos que estar unidos, argumentó. Y por lo menos nosotros de nuestra línea no nos separamos. Al contrario de lo que está corriendo en el Ayuntamiento de Madrid, donde el PP y Ciudadanos ya han defendido posiciones de voto distintas. Pese a compartir el gobierno, el Asamblea de los Partidos de Dios de Ayuso y Ignacio Aguado están actuando con la máxima lealtad en las votaciones del Pleno.'


# Llama 3 Instruct prompt shape
prompt = f"""
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{SYSTEM_PROMPT}<|eot_id|><|start_header_id|>user<|end_header_id|>

{USER_TEXT}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""

# ---------------------------
# 2. Load pipeline
# ---------------------------

pipe = pipeline(
    "text-generation",
    model="meta-llama/Llama-3.2-1B-Instruct",
    dtype="bfloat16",
    device=device,
)

# ---------------------------
# 3. Generate summary
# ---------------------------

out = pipe(
    prompt,
    max_new_tokens=1024, # Maximum number of tokens
    min_new_tokens=128, # Minimum number of tokens
    do_sample=False,     # Deactivates sampling (Always choose the most probable. Less creative but deterministic)
    top_k=50, # Sample from the n most probable tokens. 1 greedy, 50 normal, 200 creative
    top_p=0.9, # Keep tokens representing n of probability mass. Reduce to keep more probable tokens. More reliable sampling. 
    temperature=0.7, # Lower temperature for more coherent output 
    repetition_penalty=1.2 # Discourage repetition
)

print("#### SUMMARY ####")
print(out[0]["generated_text"])
