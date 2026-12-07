"""Contenido de estudio actualizado con códigos separados (ML y DL), codificación 0,1,2,
MLP regularizado (época 29), Excel y respuestas directas a la tutoría docente."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def step(title, start, end, explain, say, notes=None, code_file="rl"):
    return dict(
        title=title,
        code_file=code_file,
        start=start,
        end=end,
        explain=explain,
        say=say,
        notes=notes or [],
    )


def question(q, a):
    return dict(q=q, a=a)


RULES = [
    dict(
        id="R1",
        title="Localizar opiniones y sus aspectos",
        text="Primero se identifica la expresión de opinión y luego el elemento al que se refiere. Un listado puramente descriptivo de actividades, sin valoración asociada, no genera una extracción de aspecto.",
        example="En 'the lecturer explains clearly', la opinión es 'explains clearly' y el aspecto evaluado es 'the lecturer'.",
    ),
    dict(
        id="R2",
        title="Incluir opiniones explícitas e implícitas",
        text="Se anotan valoraciones directas y comentarios cuyo sentimiento se interpreta por el contexto educativo aunque no contengan adjetivos valorativos explícitos.",
        example="Describir una conducta docente poco colaborativa comunica una crítica aunque no aparezca la palabra 'bad'.",
    ),
    dict(
        id="R3",
        title="Conservar fragmentos literales y consecutivos",
        text="Los aspectos y opiniones se extraen como palabras consecutivas del texto original, con suficiente contexto para identificar su referente.",
        example="'this professor' conserva un referente más claro que 'professor' cuando la reseña menciona varios docentes.",
    ),
    dict(
        id="R4",
        title="Asignar una categoría por pareja aspecto-opinión",
        text="Cada pareja recibe una única categoría que combina la entidad evaluada y su atributo según el contexto de la reseña.",
        example="Course-Assessment describe la evaluación del curso; Staff-Attitude describe la actitud del docente.",
    ),
    dict(
        id="R5",
        title="Resolver pronombres y aspectos implícitos",
        text="Cuando el elemento evaluado aparece como pronombre, se revisa la oración adyacente para identificarlo. Si no se halla, se conserva el pronombre y los aspectos implícitos se marcan como null.",
        example="En una reseña de curso que dice 'It's a waste of time!', el curso es un aspecto implícito.",
    ),
    dict(
        id="R6",
        title="Usar neutral para sentimiento débil o mixto",
        text="Neutral agrupa sentimientos débiles o ligeramente positivos/negativos, así como comentarios mixtos que combinan elogios y críticas dentro de la misma reseña (frecuentemente con conectores como 'but' o 'though').",
        example="'Interesting material, but some parts are tricky.' recibe polaridad general neutral al mezclar valoración positiva y crítica.",
    ),
]

stages = []

# -----------------------------------------------------------------------------
# 1. REQUERIMIENTOS DEL MODELO
# -----------------------------------------------------------------------------
stages.append(dict(
    id="requerimientos",
    title="Requerimientos del modelo",
    subtitle="Qué problema supervisado resolvemos y por qué separamos ML y DL en dos cuadernos",
    phase="Fase 1: Requerimientos",
    inputs=[
        "Reseñas estudiantiles reales en inglés sobre cursos, docentes e instituciones (EduRABSA_SA).",
        "Etiqueta previa de polaridad en la columna output: negative, neutral o positive.",
    ],
    outputs=[
        "Predicción supervisada de una de tres clases codificadas como 0, 1 o 2 (sin usar -1).",
        "Dos flujos separados y comparables: Regresión Logística (ML) y Perceptrón Multicapa (DL).",
    ],
    steps=[
        step(
            "Definir el problema supervisado y las clases sin -1",
            29,
            34,
            [
                "Trabajamos un problema de análisis de sentimientos (sentiment analysis) supervisado multiclase en inglés. Cada fila corresponde a una reseña completa cuya etiqueta oficial viene en output.",
                "La variable de entrada útil (X) es text; la variable de salida supervisada (y) es output. Las columnas id, task_type y original_id son metadatos de trazabilidad y se descartan antes de modelar.",
                "MAPA_ETIQUETAS convierte explícitamente negative a 0, neutral a 1 y positive a 2. Nunca usamos -1 porque en aprendizaje profundo produce errores con funciones de pérdida multiclase y salidas softmax.",
            ],
            "Nuestro problema es análisis de sentimientos supervisado en tres clases sobre reseñas universitarias en inglés. Tomamos text como entrada y output como salida, y convertimos output a 0, 1 y 2 evitando -1 para mantener compatibilidad total con aprendizaje profundo.",
            [
                "Si la profesora pregunta por qué buscar literatura en inglés: el término estándar es 'sentiment analysis'.",
                "SEED = 42 fija la reproducibilidad en ambos cuadernos.",
            ],
            code_file="rl",
        ),
        step(
            "Separar Machine Learning y Deep Learning en dos cuadernos",
            87,
            97,
            [
                "Siguiendo la recomendación de tutoría, los dos algoritmos se ejecutan en cuadernos independientes: 01_EduRABSA_Regresion_Logistica_ML.ipynb para aprendizaje automático y 02_EduRABSA_MLP_Deep_Learning.ipynb para aprendizaje profundo.",
                "Regresión Logística aprende coeficientes lineales sobre las 5 000 características TF-IDF en una sola optimización (lbfgs) usando las 3 998 reseñas de entrenamiento con pesos balanceados.",
                "El MLP (Perceptrón Multicapa) requiere controles propios de Deep Learning: subdivisión interna de validación, entrenamiento por épocas con partial_fit, regularización L2 reforzada (alpha = 0,4) y parada temprana por log-loss.",
            ],
            "Separamos los algoritmos en dos notebooks independientes porque el aprendizaje profundo necesita validación interna por épocas y regularización específica, mientras que Regresión Logística se ajusta directamente sobre todo el entrenamiento.",
            [
                "Ambos notebooks leen los mismos archivos crudos para garantizar una comparación justa.",
                "Los scripts locales local_01 y local_02 replican exactamente el cálculo de los dos notebooks de Colab.",
            ],
            code_file="rl",
        ),
    ],
    questions=[
        question("¿El problema es supervisado o no supervisado? ¿Por qué?", "Supervisado de clasificación multiclase (sentiment analysis), porque cada reseña viene etiquetada en la columna output con negative, neutral o positive."),
        question("¿Por qué separaron Regresión Logística y MLP en dos notebooks?", "Porque el aprendizaje profundo requiere controles propios (validación interna estratificada, entrenamiento por épocas, regularización L2 fuerte y curvas de convergencia) que no existen en Regresión Logística."),
        question("¿Por qué nunca se debe usar -1 en la codificación de etiquetas?", "Aunque algunos clasificadores clásicos lo toleran, en aprendizaje profundo las funciones de pérdida multiclase (entropía cruzada) y capas softmax esperan índices enteros no negativos 0, 1 y 2."),
    ],
    figures=[],
))

# -----------------------------------------------------------------------------
# 2. RECOPILACIÓN DE DATOS
# -----------------------------------------------------------------------------
stages.append(dict(
    id="recopilacion",
    title="Recopilación y estructura de datos",
    subtitle="Dataset crudo en CSV y Excel, columnas de entrada/salida y partición oficial",
    phase="Fase 2: Recopilación",
    inputs=[
        "edurabsa_sa_train.csv (4 000 filas crudas) y edurabsa_sa_test.csv (2 500 filas crudas).",
        "Respaldo en Excel EduRABSA_SA_Dataset.xlsx con hojas train y test para inspección directa.",
    ],
    outputs=[
        "DataFrames crudos train_raw y test_raw con las 5 columnas oficiales del corpus.",
        "Identificación clara de variables: entrada (text), salida (output) y descartadas (id, task_type, original_id).",
    ],
    steps=[
        step(
            "Leer las particiones oficiales crudas sin mezclarlas",
            40,
            44,
            [
                "EduRABSA (Hua et al., 2025, Universidad de Auckland) reúne 6 500 reseñas en inglés de tres fuentes: Universidad de Waterloo (3 000), RateMyProfessor (3 000) y Universidad de Exeter (500).",
                "La variante EduRABSA_SA ya distribuye dos particiones oficiales separadas: 4 000 reseñas en train y 2 500 en test. Ambos notebooks leen directamente esos archivos crudos.",
                "Para responder rápido durante revisiones, el dataset crudo también está convertido a Excel en Dataset/EduRABSA_SA_Dataset.xlsx con sus dos hojas.",
            ],
            "Cargamos las dos particiones oficiales crudas del dataset en inglés: 4 000 filas de entrenamiento y 2 500 de prueba. Además tenemos el mismo dataset en Excel para mostrar sus encabezados y valores directamente.",
            [
                "Si la profesora pide abrir el conjunto de datos en crudo, abre Dataset/EduRABSA_SA_Dataset.xlsx o los CSV de Dataset/csv/.",
                "Nunca se mezclan train y test antes de limpiar o vectorizar.",
            ],
            code_file="rl",
        ),
        step(
            "Identificar columnas de entrada, salida y descartadas",
            54,
            63,
            [
                "Cada archivo tiene 5 columnas: id, task_type, original_id, text y output.",
                "La línea df[['text', 'output']].copy() deja explícito en código que solo ingresan dos columnas del dataset: text como variable de entrada (X) y output como variable de salida supervisada (y).",
                "id, task_type y original_id se descartan porque son identificadores o etiquetas constantes de tarea que no aportan información semántica y podrían inducir memorización.",
            ],
            "De las cinco columnas del dataset, el algoritmo solo toma text como variable de entrada y output como variable de salida supervisada. Las otras tres columnas (id, task_type y original_id) se descartan explícitamente en el código.",
            [
                "En la defensa, nombra siempre las columnas exactas: entrada = text, salida = output.",
                "Esta selección explícita responde directamente a la observación docente de verificar que el código sí tome las columnas del dataset.",
            ],
            code_file="rl",
        ),
    ],
    questions=[
        question("¿En qué idioma viene el conjunto de datos y cuántas filas trae?", "Viene en inglés con 6 500 reseñas crudas: 4 000 en entrenamiento y 2 500 en prueba. Tras limpiar 4 filas inválidas o vacías quedan 6 496 (3 998 train y 2 498 test)."),
        question("¿Cuáles son exactamente la variable de entrada y la variable de salida?", "La variable de entrada (X) es la columna text y la variable de salida (y) es la columna output. Las columnas id, task_type y original_id se descartan."),
        question("¿Por qué el dataset tiene dos archivos separados en lugar de un solo 70/30?", "Porque EduRABSA_SA ya trae su partición oficial de entrenamiento (61,5 %) y evaluación/prueba (38,5 %), lo que permite comparar los resultados de forma reproducible con el estudio base."),
    ],
    figures=[],
))

# -----------------------------------------------------------------------------
# 3. LIMPIEZA DE DATOS
# -----------------------------------------------------------------------------
stages.append(dict(
    id="limpieza",
    title="Limpieza de datos",
    subtitle="Normalización del texto inglés conservando negaciones y descarte de 4 registros",
    phase="Fase 3: Limpieza",
    inputs=["DataFrames crudos train_raw (4 000) y test_raw (2 500) con columnas text y output."],
    outputs=[
        "Columna text_clean normalizada y columna output_id codificada en 0, 1, 2.",
        "3 998 reseñas válidas de entrenamiento (61,5 %) y 2 498 de prueba (38,5 %).",
    ],
    steps=[
        step(
            "Normalizar texto conservando negaciones y contracciones",
            47,
            51,
            [
                "limpiar_texto pasa cada reseña a minúsculas, elimina enlaces (http/www), retira caracteres que no sean letras inglesas, espacios o apóstrofes, y compacta espacios múltiples.",
                "No se aplica eliminación agresiva de stopwords: palabras como not, no o never cambian por completo el sentido de una reseña ('not good' pasaría a ser 'good' si se borra 'not').",
                "Estas reglas son determinísticas y se aplican de manera idéntica a entrenamiento y prueba sin aprender nada de test.",
            ],
            "Limpiamos mayúsculas, enlaces y símbolos raros conservando letras inglesas, apóstrofes y negaciones como not, no y never, porque quitar stopwords en análisis de sentimientos invierte la polaridad.",
            [
                "Este bloque de limpieza mide solo 15 líneas y está incluido al inicio de ambos notebooks para que cada uno sea autocontenido.",
            ],
            code_file="rl",
        ),
        step(
            "Filtrar registros inválidos y construir output_id",
            54,
            68,
            [
                "preparar_datos toma únicamente ['text', 'output'], normaliza output en minúsculas sin espacios y conserva solo etiquetas pertenecientes a negative, neutral o positive.",
                "Luego limpia text en text_clean y descarta cualquier fila cuyo texto quede vacío. En total se eliminan 4 filas: 2 en train (1 etiqueta nula y 1 texto solo con símbolos '+++') y 2 en test (1 etiqueta nula y 1 texto sin letras inglesas).",
                "Finalmente aplica out['output'].map(MAPA_ETIQUETAS).astype(int) para crear output_id con enteros 0, 1 y 2.",
            ],
            "Al validar etiquetas y textos se descartaron exactamente dos filas en entrenamiento y dos en prueba, quedando 3 998 reseñas de entrenamiento y 2 498 de prueba, ya con su etiqueta numérica 0, 1 y 2.",
            [
                "Total limpio = 6 496 reseñas (61,5 % entrenamiento y 38,5 % prueba).",
            ],
            code_file="rl",
        ),
    ],
    questions=[
        question("¿Por qué no eliminaron stopwords?", "Porque en análisis de sentimientos las palabras de negación como not, no o never suelen estar en listas de stopwords; quitarlas convertiría 'not good' en 'good'."),
        question("¿Cuántos registros se eliminaron en la limpieza y por qué?", "Cuatro en total: dos en entrenamiento y dos en prueba (en cada conjunto, uno por etiqueta inválida/ausente en output y otro porque quedó vacío tras quitar símbolos no alfabéticos)."),
        question("¿Por qué mantienen la limpieza en ambos notebooks?", "Porque cada notebook recibe los CSV crudos directamente; incluir las 15 líneas de limpieza hace que ambos cuadernos sean reproducibles y transparentes en Colab."),
    ],
    figures=[
        dict(
            file="diagrama_limpieza_datos.png",
            caption="Resumen de reglas de limpieza y conteo antes y después",
            explain="De 6 500 reseñas crudas (4 000 train y 2 500 test) se conservan 6 496 limpias (3 998 train y 2 498 test).",
        )
    ],
))

# -----------------------------------------------------------------------------
# 4. ETIQUETADO DE DATOS
# -----------------------------------------------------------------------------
stages.append(dict(
    id="etiquetado",
    title="Etiquetado y codificación numérica",
    subtitle="Las seis reglas de EduRABSA (R1 a R6) y la conversión explícita 0, 1, 2 sin -1",
    phase="Fase 4: Etiquetado",
    inputs=[
        "Etiquetas manuales oficiales de EduRABSA_SA en la columna output (texto).",
        "Protocolo de seis reglas de anotación del estudio original (Hua et al., 2025).",
    ],
    outputs=[
        "Variable objetivo numérica output_id: negative = 0, neutral = 1, positive = 2.",
        "Distribución verificada: 954/952/2 092 en train y 648/538/1 312 en test.",
    ],
    rules=RULES,
    steps=[
        step(
            "Aplicar la conversión numérica explícita (0, 1, 2 sin -1)",
            30,
            34,
            [
                "En el CSV crudo, output viene como texto ('negative', 'neutral', 'positive'). Los algoritmos requieren valores numéricos para calcular funciones de pérdida y gradientes.",
                "Definimos MAPA_ETIQUETAS = {'negative': 0, 'neutral': 1, 'positive': 2} e ID_A_ETIQUETA para decodificar al mostrar resultados y en el dashboard.",
                "Evitamos -1 de forma deliberada: en redes neuronales (MLP / Deep Learning) los índices de clase deben ser enteros no negativos contiguos desde 0.",
            ],
            "Transformamos las etiquetas textuales de output a enteros no negativos: negative es 0, neutral es 1 y positive es 2. Nunca usamos -1 porque genera problemas en aprendizaje profundo.",
            [
                "Esta fue una de las preguntas clave de la profesora: recordar de memoria negative=0, neutral=1, positive=2.",
                "En train limpio hay 954 negativos (23,9 %), 952 neutrales (23,8 %) y 2 092 positivos (52,3 %).",
            ],
            code_file="rl",
        ),
        step(
            "Conectar las seis reglas del caso de estudio con la clase neutral",
            54,
            63,
            [
                "En el estudio original de EduRABSA, un especialista etiquetó manualmente las reseñas con la herramienta ASQE-DPT siguiendo seis reglas exactas (R1 a R6).",
                "R1 a R5 guían la identificación de opiniones, aspectos, categorías y pronombres. R6 define cuándo asignar neutral: sentimientos muy débiles o reseñas mixtas que mezclan elogios y críticas (por ejemplo con 'but' o 'though').",
                "Nuestra práctica usa las etiquetas globales oficiales de EduRABSA_SA sin re-etiquetar manualmente; R6 explica por qué neutral es la clase más difícil de separar para ambos clasificadores.",
            ],
            "El caso de estudio tiene seis reglas exactas de etiquetado (R1 a R6). La más relevante para explicar nuestros resultados es R6, porque agrupa en neutral tanto comentarios con sentimiento débil como reseñas mixtas que combinan elogio y crítica.",
            [
                "Las seis reglas completas están en las tarjetas de abajo para repasarlas antes de la defensa.",
            ],
            code_file="mlp",
        ),
    ],
    questions=[
        question("¿Cómo transformaron las etiquetas de texto para que trabajen los algoritmos?", "Mediante un diccionario explícito sin valores negativos: negative = 0, neutral = 1 y positive = 2 (columna output_id). Nunca usamos -1."),
        question("¿Por qué el caso de estudio etiquetó ciertos comentarios como neutral?", "Por la Regla R6 de EduRABSA: se asigna neutral a sentimientos muy débiles o a comentarios mixtos que mezclan elogios y críticas en el mismo texto (por ejemplo unidos con 'but')."),
        question("¿El conjunto de datos está balanceado entre las tres clases?", "No. Positive representa algo más de la mitad del corpus (52,3 % en train y 52,5 % en test), mientras negative y neutral rondan entre 21,5 % y 25,9 %. Por eso usamos class_weight='balanced' en Regresión Logística y F1 macro para evaluar."),
    ],
    figures=[
        dict(
            file="distribucion_clases.png",
            caption="Distribución de clases en entrenamiento (3 998) y prueba (2 498)",
            explain="Positive (código 2) es la clase mayoritaria en ambas particiones; negative (0) y neutral (1) tienen proporciones menores y similares entre sí.",
        )
    ],
))

# -----------------------------------------------------------------------------
# 5. INGENIERÍA DE CARACTERÍSTICAS
# -----------------------------------------------------------------------------
stages.append(dict(
    id="caracteristicas",
    title="Ingeniería de características (TF-IDF + N-gramas)",
    subtitle="Mismas técnicas base en ambos algoritmos para comparación justa, sin fuga de datos",
    phase="Fase 5: Características",
    inputs=["Columna text_clean de entrenamiento (3 998) y prueba (2 498)."],
    outputs=[
        "Matrices dispersas TF-IDF de 3 998 x 5 000 (train) y 2 498 x 5 000 (test).",
        "Vectores objetivo enteros y_train e y_test (0, 1, 2).",
    ],
    steps=[
        step(
            "Aplicar tokenización, unigramas/bigramas y TF-IDF en ambos modelos",
            71,
            84,
            [
                "Tanto Regresión Logística (ML) como MLP (DL) aplican las mismas técnicas de ingeniería de características sobre text_clean: tokenización, generación de unigramas y bigramas con ngram_range=(1, 2) y ponderación TF-IDF.",
                "Usar la misma representación en ambos cuadernos garantiza que la comparación entre ML y DL sea justa y mida el efecto del algoritmo, no diferencias de vocabulario.",
                "Los parámetros son: max_features=5000, min_df=2, max_df=0.95 y sublinear_tf=True (1 + log(tf)), sin lista de stopwords para conservar negaciones como 'not clear' o 'no help'.",
            ],
            "Aplicamos exactamente las mismas técnicas de ingeniería de características en ambos algoritmos: tokenización, unigramas y bigramas (1, 2) y ponderación TF-IDF con 5 000 términos y sin quitar stopwords. Así la comparación entre ML y DL se hace sobre la misma matriz.",
            [
                "fit_transform se ejecuta únicamente sobre train_df['text_clean']; sobre test solo se aplica transform.",
                "Cada fila representa una reseña y cada columna uno de los 5 000 unigramas o bigramas del vocabulario.",
            ],
            code_file="rl",
        ),
        step(
            "Verificar qué cambia después de TF-IDF en el notebook de MLP",
            77,
            90,
            [
                "En el cuaderno 02 (MLP), la matriz X_train (3 998 x 5 000) y y_train (enteros 0, 1, 2) se construyen con la misma configuración TF-IDF.",
                "La diferencia aparece inmediatamente después: en lugar de entrenar en un solo paso, el MLP divide X_train en 85 % ajuste interno (3 398) y 15 % validación interna (600) para monitorear épocas y controlar regularización.",
                "X_test (2 498 x 5 000) permanece intacto hasta el final de la ejecución.",
            ],
            "En el cuaderno de MLP usamos el mismo TF-IDF de unigramas y bigramas, pero a partir de esa matriz el flujo se separa: dividimos train en 85 % ajuste y 15 % validación interna para controlar las épocas de la red neuronal.",
            [],
            code_file="mlp",
        ),
    ],
    questions=[
        question("¿Usaron las mismas técnicas de ingeniería de características para ML y DL o distintas?", "Usamos las mismas técnicas base en ambos algoritmos: tokenización, unigramas y bigramas (ngram_range=(1,2)) y TF-IDF (5 000 términos, sin stopwords) para comparar ML y DL en igualdad de condiciones."),
        question("¿Por qué utilizan fit_transform en train y solo transform en test?", "Para aprender el vocabulario y los pesos IDF exclusivamente con entrenamiento y evitar fuga de datos desde el conjunto de prueba."),
        question("¿Para qué sirven los bigramas en este proyecto?", "Para capturar pares consecutivos que cambian el sentido de una palabra aislada, sobre todo negaciones como 'not good', 'not clear' o 'no help'."),
    ],
    figures=[],
))

# -----------------------------------------------------------------------------
# 6. ENTRENAMIENTO DEL MODELO
# -----------------------------------------------------------------------------
stages.append(dict(
    id="entrenamiento",
    title="Entrenamiento y control de convergencia",
    subtitle="Particiones exactas (61,5 % / 38,5 %), Regresión Logística y MLP regularizado en 30 épocas",
    phase="Fase 6: Entrenamiento",
    inputs=[
        "Entrenamiento oficial: 3 998 reseñas (61,5 % del corpus limpio).",
        "Prueba oficial reservada: 2 498 reseñas (38,5 % del corpus limpio).",
    ],
    outputs=[
        "Regresión Logística ajustada sobre las 3 998 reseñas con class_weight='balanced'.",
        "MLP regularizado (32, 16), alpha=0,4, lr=0,0005, mejor época 29 (val_loss = 0,6324).",
    ],
    steps=[
        step(
            "Entrenar Regresión Logística (Notebook 01 - ML)",
            87,
            97,
            [
                "LogisticRegression se entrena con las 3 998 reseñas de entrenamiento oficial (61,5 % del corpus), usando C=1.0, solver='lbfgs', max_iter=1000 y class_weight='balanced'.",
                "class_weight='balanced' aumenta el peso relativo de las clases minoritarias (negative = 0 y neutral = 1) durante la optimización para evitar que positive (2) domine el ajuste.",
                "No requiere bucle manual por épocas porque lbfgs optimiza directamente la función convexa hasta converger.",
            ],
            "En el primer notebook entrenamos Regresión Logística con las 3 998 reseñas de entrenamiento, C igual a 1, optimizador lbfgs y pesos balanceados para compensar que la clase positiva es más frecuente.",
            [
                "Partición en RL: 61,5 % entrenamiento (3 998) y 38,5 % prueba (2 498).",
            ],
            code_file="rl",
        ),
        step(
            "Configurar el MLP regularizado y la partición 85/15 interna (Notebook 02 - DL)",
            92,
            114,
            [
                "En pruebas iniciales con capas (64, 32), alpha=0,01 y tasa 0,001, el MLP sobreajustaba rápido: la pérdida de validación rebotaba hacia arriba tras la época 4 mientras entrenamiento caía a 0,04.",
                "Para corregir el sobreajuste y lograr curvas convergentes, redujimos la capacidad a dos capas ocultas de (32, 16) neuronas, elevamos la regularización L2 a alpha = 0,4 y bajamos learning_rate_init a 0,0005 con batch_size = 64 y activación ReLU.",
                "Solo sobre el conjunto oficial de entrenamiento (3 998 reseñas) se separa una validación interna estratificada del 15 %: quedan 3 398 reseñas para ajustar pesos (52,3 % del total) y 600 para validación interna (9,2 % del total). El 38,5 % de prueba (2 498) no se toca.",
            ],
            "Para corregir el sobreajuste del MLP redujimos las capas ocultas a 32 y 16 neuronas, subimos la regularización L2 alpha a 0,4 y bajamos la tasa de aprendizaje a 0,0005. Dividimos solo el entrenamiento oficial en 3 398 filas de ajuste (52,3 % del total) y 600 de validación interna (9,2 %), sin tocar las 2 498 de prueba (38,5 %).",
            [
                "Suma exacta del corpus limpio: 52,3 % + 9,2 % + 38,5 % = 100,0 % (3 398 + 600 + 2 498 = 6 496).",
                "Esta suma exacta responde directo a la duda de la profesora sobre las divisiones 70/20/20.",
            ],
            code_file="mlp",
        ),
        step(
            "Ejecutar 30 épocas y graficar solo Entrenamiento y Validación",
            121,
            155,
            [
                "El ciclo ejecuta hasta 30 épocas con partial_fit, permutando el orden de las 3 398 filas en cada época con semilla reproducible (SEED + epoca).",
                "En cada época se registran accuracy y log-loss únicamente para entrenamiento (3 398) y validación interna (600). Eliminamos la curva de test del gráfico de épocas porque test debe permanecer cerrado hasta la evaluación final.",
                "La pérdida de validación desciende de forma progresiva desde 1,0619 (época 1) hasta 0,6324 (época 29) sin rebotar, y el accuracy de validación sube de 0,5500 hasta estabilizarse en 0,7167. Se conservan los pesos de la época 29.",
            ],
            "El MLP corre 30 épocas con partial_fit mostrando solo dos curvas: entrenamiento y validación interna. La pérdida de validación baja de 1,0619 a 0,6324 sin rebotar y se guardan los pesos de la época 29.",
            [
                "El conjunto de prueba (2 498) solo se evalúa al final con los pesos de la época 29.",
            ],
            code_file="mlp",
        ),
    ],
    questions=[
        question("¿Cuál es exactamente la división de datos en entrenamiento, validación y prueba?", "De las 6 496 reseñas limpias: 3 998 son entrenamiento oficial (61,5 %) y 2 498 son prueba oficial (38,5 %). En el MLP, el entrenamiento oficial se subdivide internamente en 3 398 de ajuste (52,3 % del total) y 600 de validación interna (9,2 % del total)."),
        question("¿Por qué la gráfica de curvas del MLP ahora tiene solo dos líneas y no tres?", "Porque el conjunto de prueba (test) no debe intervenir durante las épocas de entrenamiento. Las curvas de aprendizaje muestran únicamente entrenamiento (3 398) y validación interna (600); la prueba (2 498) se evalúa solo al final."),
        question("¿Cómo corrigieron el sobreajuste del MLP que señaló la profesora?", "Redujimos la arquitectura de (64, 32) a (32, 16), aumentamos la regularización L2 alpha de 0,01 a 0,4 y ajustamos la tasa inicial a 0,0005. Así la pérdida de validación dejó de rebotar y convergió suavemente hasta 0,6324 en la época 29."),
    ],
    figures=[
        dict(
            file="mlp_curvas_aprendizaje.png",
            caption="Curvas de rendimiento (accuracy) y pérdida (log-loss) del MLP en 30 épocas",
            explain="Dos curvas limpias: Entrenamiento (3 398) y Validación interna (600). La pérdida de validación baja de 1,0619 a 0,6324 sin rebote y la línea vertical marca la época elegida (29).",
        )
    ],
))

# -----------------------------------------------------------------------------
# 7. EVALUACIÓN DEL MODELO
# -----------------------------------------------------------------------------
stages.append(dict(
    id="evaluacion",
    title="Evaluación comparativa (Tablas, ROC y Matriz)",
    subtitle="Resultados reales sobre las 2 498 reseñas de prueba y criterio de selección",
    phase="Fase 7: Evaluación",
    inputs=[
        "Modelos finales guardados: Regresión Logística y MLP (época 29).",
        "Conjunto oficial de prueba: X_test (2 498 x 5 000) e y_test (0, 1, 2).",
    ],
    outputs=[
        "Regresión Logística en test: Accuracy 0,7234 | Precisión* 0,6865 | Recall* 0,6978 | F1* 0,6889 | AUC 0,8746.",
        "MLP en test: Accuracy 0,7318 | Precisión* 0,6781 | Recall* 0,6609 | F1* 0,6664 | AUC 0,8764.",
    ],
    steps=[
        step(
            "Calcular métricas globales y por clase con etiquetas 0, 1, 2",
            184,
            200,
            [
                "evaluar() calcula Accuracy, Precisión macro (*), Recall macro (*), F1 macro (*), AUC macro One-vs-Rest y la matriz de confusión 3x3 usando labels=[0, 1, 2].",
                "En prueba oficial (2 498 reseñas), MLP logra el mayor Accuracy (0,7318) y el mayor AUC macro (0,8764). Regresión Logística gana en Precisión macro (0,6865), Recall macro (0,6978) y F1 macro (0,6889).",
                "Se selecciona Regresión Logística como modelo predeterminado del dashboard porque obtiene el mayor F1 macro, métrica que pondera por igual las tres polaridades sin dejarse arrastrar por la clase mayoritaria positive.",
            ],
            "En las 2 498 reseñas de prueba, MLP alcanza mayor accuracy (0,7318) y AUC macro (0,8764), pero elegimos Regresión Logística para el prototipo por su mayor F1 macro (0,6889) y mejor equilibrio entre las tres clases.",
            [
                "En entrenamiento (3 998): RL obtiene F1* 0,8910 (Acc 0,8974) y MLP obtiene F1* 0,8786 (Acc 0,9022), ya sin la brecha extrema del sobreajuste anterior.",
            ],
            code_file="mlp",
        ),
        step(
            "Leer matrices de confusión 3x3 y errores graves",
            258,
            277,
            [
                "En la matriz de confusión de prueba, la diagonal muestra aciertos: Regresión Logística acierta 465 negativos, 322 neutrales y 1 020 positivos (1 807 / 2 498 = 0,7234).",
                "MLP acierta 457 negativos, 212 neutrales y 1 159 positivos (1 828 / 2 498 = 0,7318; recall positivo de 88,3 %).",
                "Sin embargo, MLP clasifica 94 reseñas negativas como positivas, más del doble que Regresión Logística (46 casos), y recupera menos reseñas neutrales (recall 39,4 % frente a 59,9 % de RL).",
            ],
            "En la matriz de confusión se ve que MLP acierta más reseñas positivas (1 159 frente a 1 020), pero comete más del doble de errores graves negativo hacia positivo (94 frente a 46) y recupera menos neutrales que Regresión Logística.",
            [
                "Para hablar de VP, FP, FN y VN en 3 clases se elige primero una clase objetivo y se agrupan las otras dos como resto (puedes practicarlo en el panel interactivo de abajo).",
            ],
            code_file="mlp",
        ),
        step(
            "Interpretar las curvas ROC One-vs-Rest en prueba",
            280,
            299,
            [
                "Cada curva ROC compara una clase frente a las otras dos (One-vs-Rest) usando las probabilidades de predict_proba.",
                "Ambos modelos discriminan muy bien los extremos: en negative (0) obtienen AUC 0,9105 (RL) y 0,9096 (MLP); en positive (2) alcanzan 0,9136 (RL) y 0,9145 (MLP).",
                "Neutral (1) tiene menor AUC (0,7996 en RL y 0,8050 en MLP) debido a la ambigüedad de comentarios mixtos descrita en la Regla R6.",
            ],
            "En las curvas ROC One-vs-Rest ambos modelos superan 0,90 de AUC en negativo y positivo, mientras neutral queda cerca de 0,80 por los comentarios mixtos de la Regla R6. No hace falta curva ROC de entrenamiento porque la generalización se evalúa en prueba.",
            [
                "AUC mide separación de probabilidades en todos los umbrales; no equivale al accuracy.",
            ],
            code_file="mlp",
        ),
    ],
    questions=[
        question("¿Cuál modelo es mejor y por qué eligieron Regresión Logística para el dashboard?", "Regresión Logística obtuvo el mayor F1 macro en prueba (0,6889 frente a 0,6664 del MLP), mejor recall macro (0,6978 frente a 0,6609) y redujo a la mitad los errores graves de clasificar una crítica negativa como positiva (46 frente a 94)."),
        question("¿Por qué la clase neutral tiene el F1 más bajo en ambos algoritmos?", "Porque según la Regla R6 de EduRABSA, neutral incluye tanto sentimientos débiles como reseñas mixtas con elogios y críticas simultáneas, algo difícil de separar usando solo frecuencias TF-IDF."),
        question("¿Hace falta incluir curva ROC de entrenamiento?", "No. Las curvas ROC y la matriz de confusión se reportan sobre prueba (test) para evaluar generalización en datos no vistos; para entrenamiento ya se reporta el AUC macro en la Tabla 5 (0,9820 y 0,9765)."),
    ],
    figures=[
        dict(
            file="matrices_confusion_test.png",
            caption="Matrices de confusión 3x3 sobre las 2 498 reseñas de prueba",
            explain="RL acierta 465 negativos, 322 neutrales y 1 020 positivos (46 neg->pos). MLP acierta 457 negativos, 212 neutrales y 1 159 positivos (94 neg->pos).",
        ),
        dict(
            file="curvas_roc_ovr_test.png",
            caption="Curvas ROC One-vs-Rest en evaluación (test)",
            explain="AUC macro: 0,8746 en Regresión Logística y 0,8764 en MLP. Los polos negative y positive superan 0,90 en ambos modelos.",
        ),
        dict(
            file="comparacion_metricas.png",
            caption="Comparación de métricas principales en entrenamiento y prueba",
            explain="Con la regularización del MLP (alpha=0,4), la brecha entre entrenamiento y prueba es comparable a la de Regresión Logística.",
        ),
    ],
))

# -----------------------------------------------------------------------------
# 8. IMPLEMENTACIÓN Y DASHBOARD
# -----------------------------------------------------------------------------
stages.append(dict(
    id="implementacion",
    title="Implementación y dashboard en Flask",
    subtitle="Empaquetado .joblib (5,21 MB), decodificación 0, 1, 2 e inferencia sin reentrenar",
    phase="Fase 8: Implementación",
    inputs=[
        "Paquete edurabsa_modelos_dashboard.joblib (5,21 MB) con TF-IDF, RL, MLP y diccionario id_to_label.",
        "Reseña individual en inglés o archivo CSV con columna text y sin columna output.",
    ],
    outputs=[
        "Polaridad predicha (negative, neutral o positive) y probabilidades estimadas por clase.",
        "Resumen visual por lotes y descarga de resultados en CSV.",
    ],
    steps=[
        step(
            "Exportar vectorizador, modelos y mapa de decodificación (.joblib)",
            331,
            362,
            [
                "local_02_mlp_deep_learning.py empaqueta en edurabsa_modelos_dashboard.joblib (5,21 MB) el vectorizador TF-IDF entrenado, ambos clasificadores (Regresión Logística y MLP regularizado), label_to_id, id_to_label y las métricas de prueba.",
                "Guardar ambos modelos ya entrenados evita reentrenar cada vez que se abre la aplicación web.",
                "El paquete se copia automáticamente en Codigos/ y en Dashboard/.",
            ],
            "Guardamos el vectorizador TF-IDF, los dos modelos entrenados y el diccionario de decodificación 0, 1, 2 en un archivo joblib liviano de 5,21 MB para que el dashboard prediga al instante sin reentrenar.",
            [],
            code_file="mlp",
        ),
        step(
            "Validar entradas sin etiqueta y decodificar predicciones en Flask",
            142,
            187,
            [
                "Dashboard/app.py carga el paquete .joblib al iniciar, rechaza CSV que incluyan la columna output (para asegurar datos nuevos sin etiqueta) y aplica la misma función limpiar_texto.",
                "Luego transforma con vectorizer.transform (nunca fit), verifica que la reseña contenga al menos un término del vocabulario entrenado y ejecuta predict y predict_proba.",
                "Como los modelos fueron entrenados con 0, 1 y 2, app.py traduce las predicciones y el orden de columnas de probabilidad usando id_to_label ({0: 'negative', 1: 'neutral', 2: 'positive'}).",
            ],
            "El backend en Flask valida que el CSV tenga text y no tenga output, aplica la misma limpieza y transforma con el vocabulario ya entrenado. Luego decodifica las salidas 0, 1 y 2 a texto con id_to_label y devuelve la clase con mayor probabilidad.",
            [
                "En la prueba individual ('The course includes weekly lectures, laboratory sessions and a final examination.'), RL predice Neutral con 50,7 %.",
                "En el CSV demo (9 reseñas), RL predice 3 negativas, 2 neutrales y 4 positivas.",
            ],
            code_file="dashboard",
        ),
    ],
    questions=[
        question("¿Por qué el dashboard rechaza un CSV si trae la columna output?", "Para demostrar inferencia real sobre datos sin etiqueta conocida. Si trajera output, el usuario estaría subiendo reseñas ya resueltas."),
        question("¿Cómo traduce el dashboard los números 0, 1 y 2 de los modelos a texto?", "Mediante el diccionario id_to_label guardado dentro de edurabsa_modelos_dashboard.joblib, que mapea 0 a negative, 1 a neutral y 2 a positive."),
        question("¿Cada vez que cambian de Regresión Logística a MLP en la interfaz se vuelve a entrenar?", "No. Ambos modelos vienen serializados y listos en el archivo .joblib de 5,21 MB; cambiar el selector solo cambia qué estimador llama a predict_proba."),
    ],
    figures=[],
))

# -----------------------------------------------------------------------------
# 9. MONITOREO DEL MODELO (PROPUESTA)
# -----------------------------------------------------------------------------
stages.append(dict(
    id="monitoreo",
    title="Monitoreo del modelo (propuesta)",
    subtitle="Cuatro controles periódicos propuestos para sostener el rendimiento por semestre",
    phase="Fase 9: Monitoreo",
    inputs=[
        "Reseñas nuevas de semestres futuros que llegan al sistema.",
        "Muestras auditadas manualmente para recalcular métricas reales.",
    ],
    outputs=[
        "Cuatro controles propuestos: OOV, auditoría muestral, umbral de confianza 0,55 y reemplazo versionado.",
    ],
    steps=[
        step(
            "Control actual implementado: rechazo de reseñas sin vocabulario conocido",
            159,
            167,
            [
                "El control que ya funciona hoy en Dashboard/app.py comprueba si features.getnnz(axis=1) == 0: si una reseña no contiene ninguna palabra del vocabulario TF-IDF de 5 000 términos, el sistema avisa al usuario en lugar de emitir una predicción vacía.",
                "Como propuesta futura de monitoreo semestral, se plantea medir la tasa de vocabulario fuera de diccionario (OOV) en cada período académico para detectar deriva léxica (por ejemplo nuevos nombres de plataformas o herramientas de IA generativa).",
            ],
            "Hoy el dashboard ya bloquea reseñas que no tienen ningún término del vocabulario entrenado. Como propuesta de monitoreo semestral planteamos vigilar la tasa de palabras nuevas fuera de diccionario (OOV).",
            [
                "Aclarar siempre en la defensa qué está implementado hoy y qué es propuesta futura.",
            ],
            code_file="dashboard",
        ),
        step(
            "Auditoría muestral, umbral de confianza 0,55 y reemplazo versionado",
            184,
            200,
            [
                "El segundo control propone auditar manualmente una muestra estratificada de comentarios cada fin de semestre para recalcular F1 macro y vigilar el recall de negative y neutral.",
                "El tercer control propone derivar a revisión humana prioritaria las predicciones cuya probabilidad máxima sea inferior a 0,55, ya que suelen corresponder a comentarios mixtos.",
                "El cuarto control prohíbe el reentrenamiento automático en producción: un modelo candidato solo reemplaza al vigente tras superarlo en un conjunto de prueba actualizado, registrando semilla, versión de scikit-learn e hiperparámetros.",
            ],
            "Proponemos cuatro controles por semestre: seguimiento de vocabulario nuevo (OOV), auditoría manual para recalcular F1 macro, revisión prioritaria de predicciones con confianza menor a 0,55 y reemplazo controlado sin reentrenamiento automático.",
            [],
            code_file="mlp",
        ),
    ],
    questions=[
        question("¿Los cuatro controles de monitoreo ya están programados en el dashboard?", "No; como pide la consigna, la fase 9 es una propuesta técnica. Lo implementado hoy es el rechazo de reseñas sin términos conocidos en TF-IDF."),
        question("¿Por qué proponen un umbral de 0,55 para revisión humana?", "Porque en clasificación de tres clases, una probabilidad máxima por debajo de 0,55 indica duda entre clases, frecuente en comentarios mixtos que mezclan elogios y críticas."),
    ],
    figures=[],
))

data = {
    "title": "EduRABSA - Taller de estudio del Grupo 8",
    "description": "Guía interactiva actualizada con los dos códigos separados (ML y DL), codificación 0, 1, 2, MLP regularizado en 30 épocas y respuestas para la defensa.",
    "source_rl": "Codigos/local_01_regresion_logistica.py",
    "source_mlp": "Codigos/local_02_mlp_deep_learning.py",
    "source_dashboard": "Dashboard/app.py",
    "code_line_numbers": "Las líneas señaladas corresponden a los scripts locales separados (local_01 y local_02) y a Dashboard/app.py, equivalentes a los dos notebooks de Google Colab.",
    "stages": stages,
    "study_notes": [
        "Variables exactas: entrada = text, salida = output (codificada como negative=0, neutral=1, positive=2 sin -1). Descartadas: id, task_type, original_id.",
        "Partición exacta: 6 496 reseñas limpias = 3 998 train (61,5 %) + 2 498 test (38,5 %). En MLP, train se divide en 3 398 ajuste (52,3 %) + 600 validación interna (9,2 %).",
        "Ingeniería de características: ambos algoritmos usan tokenización, unigramas/bigramas (1, 2) y TF-IDF (5 000 términos, sin stopwords) en dos notebooks separados.",
        "Modelo elegido para el dashboard: Regresión Logística (F1* = 0,6889 frente a 0,6664 del MLP; 46 errores graves neg->pos frente a 94 del MLP).",
    ],
}

ROOT.mkdir(parents=True, exist_ok=True)
(ROOT / "etapas").mkdir(exist_ok=True)
for stage_data in data["stages"]:
    (ROOT / "etapas" / f"{stage_data['id']}.json").write_text(
        json.dumps(stage_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
data["stage_files"] = [f"etapas/{s['id']}.json" for s in data.pop("stages")]
(ROOT / "curriculum.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def parameter(
    key, label, model, default, kind, meaning, up, down, start, end, say,
    code_file="rl", options=None, minimum=None, maximum=None, increment=None, editable=True
):
    record = dict(
        key=key,
        label=label,
        model=model,
        group=model,
        default=default,
        type=kind,
        meaning=meaning,
        up=up,
        down=down,
        where=dict(code_file=code_file, start=start, end=end),
        say=say,
        editable=editable,
    )
    if options is not None:
        record["options"] = options
    if minimum is not None:
        record["min"] = minimum
    if maximum is not None:
        record["max"] = maximum
    if increment is not None:
        record["step"] = increment
    return record


parameters = [
    parameter(
        "max_features", "Tamaño máximo del vocabulario", "tfidf", 5000, "integer",
        "Limita cuántas columnas de unigramas y bigramas conserva TF-IDF tras aplicar min_df y max_df. Se usa igual en ambos modelos.",
        "Amplía el vocabulario y puede conservar expresiones poco frecuentes, pero eleva memoria, tiempo y riesgo de sobreajuste en el MLP.",
        "Reduce columnas y acelera el entrenamiento, pero puede descartar expresiones útiles para distinguir clases.",
        71, 77,
        "max_features fija el vocabulario global en 5 000 unigramas y bigramas compartidos por todas las reseñas.",
        code_file="rl", minimum=100, maximum=10000, increment=100,
    ),
    parameter(
        "ngram_range", "Longitud de los n-gramas", "tfidf", [1, 2], "select",
        "Incluye palabras individuales (unigramas) y pares consecutivos (bigramas). Permite representar negaciones como 'not good' o 'no help'.",
        "Agregar trigramas (1, 3) multiplica los candidatos y la dispersión de la matriz.",
        "Usar solo (1, 1) simplifica el vocabulario, pero separa combinaciones de negación.",
        71, 77,
        "Combinamos unigramas y bigramas (1, 2) en ambos algoritmos para capturar negaciones compuestas.",
        code_file="rl", options=[[1, 1], [1, 2], [2, 2], [1, 3]],
    ),
    parameter(
        "min_df", "Mínimo de reseñas por término", "tfidf", 2, "integer",
        "Un término debe aparecer en al menos dos reseñas de entrenamiento para entrar al vocabulario.",
        "Filtra más palabras poco comunes y reduce ruido léxico, aunque puede quitar términos específicos de clases minoritarias.",
        "Con min_df=1 entran términos únicos de una sola reseña, aumentando el riesgo de memorización.",
        71, 77,
        "min_df=2 exige presencia en al menos dos documentos de entrenamiento, reduciendo ruido.",
        code_file="rl", minimum=1, maximum=30, increment=1,
    ),
    parameter(
        "max_df", "Máxima proporción de reseñas por término", "tfidf", 0.95, "number",
        "Excluye términos presentes en más del 95 % de las reseñas de entrenamiento.",
        "Acercarlo a 1,0 deja pasar términos presentes en casi todo el corpus.",
        "Bajarlo filtra más palabras frecuentes y podría eliminar términos útiles.",
        71, 77,
        "max_df=0,95 retira expresiones presentes en más del 95 % del entrenamiento.",
        code_file="rl", minimum=0.5, maximum=1.0, increment=0.05,
    ),
    parameter(
        "sublinear_tf", "Frecuencia logarítmica", "tfidf", True, "boolean",
        "Aplica 1 + log(tf) para amortiguar repeticiones exageradas de una misma palabra dentro de una reseña.",
        "Activado evita que repetir muchas veces una palabra domine el vector de la reseña.",
        "Desactivado utiliza el conteo bruto de frecuencia antes de aplicar IDF.",
        71, 77,
        "sublinear_tf=True suaviza las repeticiones mediante escala logarítmica.",
        code_file="rl", options=[True, False],
    ),
    parameter(
        "C", "Regularización inversa (RL)", "rl", 1.0, "number",
        "Controla de forma inversa la regularización L2 en Regresión Logística.",
        "Un C mayor reduce la regularización y permite coeficientes más grandes.",
        "Un C menor refuerza la regularización y restringe el tamaño de los coeficientes.",
        87, 94,
        "En Regresión Logística, C=1,0 equilibra el ajuste; bajarlo aumenta la regularización, al revés que alpha en MLP.",
        code_file="rl", minimum=0.01, maximum=20, increment=0.1,
    ),
    parameter(
        "class_weight", "Peso de las clases (RL)", "rl", "balanced", "select",
        "Asigna pesos inversamente proporcionales a la frecuencia de cada clase durante fit.",
        "balanced mejora la recuperación de negative (0) y neutral (1) y reduce errores graves negativo hacia positivo.",
        "None trata todas las observaciones igual, favoreciendo a la clase mayoritaria positive (2).",
        87, 94,
        "balanced no crea datos sintéticos; compensa el desbalance de clases dentro de la función de pérdida.",
        code_file="rl", options=["balanced", None],
    ),
    parameter(
        "max_iter", "Máximo de iteraciones (RL)", "rl", 1000, "integer",
        "Límite de iteraciones para que el optimizador lbfgs converja.",
        "Da más margen de convergencia si apareciera ConvergenceWarning.",
        "Un límite demasiado bajo puede detener el ajuste antes de converger.",
        87, 94,
        "max_iter=1000 es el tope de lbfgs y no equivale a las épocas del MLP.",
        code_file="rl", minimum=10, maximum=2000, increment=10,
    ),
    parameter(
        "hidden_layer_sizes", "Capas ocultas y neuronas (MLP)", "mlp", [32, 16], "select",
        "Define dos capas ocultas de 32 y 16 neuronas. Se redujo desde (64, 32) para frenar el sobreajuste sobre 3 398 filas.",
        "Más neuronas aumentan la capacidad y el número de pesos, elevando el riesgo de sobreajuste con 5 000 entradas.",
        "Menos neuronas simplifican la red y reducen sobreajuste, aunque con muy pocas puede subajustar.",
        92, 102,
        "Elegimos dos capas ocultas de 32 y 16 neuronas para controlar la capacidad de la red y evitar que memorice el entrenamiento.",
        code_file="mlp", options=[[32], [32, 16], [64, 32], [128, 64]],
    ),
    parameter(
        "alpha", "Regularización L2 (MLP)", "mlp", 0.4, "number",
        "Penaliza pesos grandes en la red neuronal. Subirlo de 0,01 a 0,4 eliminó el rebote de pérdida en validación.",
        "Aumenta la penalización L2; si se excede (por ejemplo >= 1,5), la red puede subajustar hacia la clase mayoritaria.",
        "Bajarlo demasiado (como 0,01) provoca sobreajuste rápido en pocas épocas.",
        92, 102,
        "alpha=0,4 fue el ajuste clave que estabilizó la pérdida de validación hasta 0,6324 sin rebote.",
        code_file="mlp", minimum=0, maximum=2.0, increment=0.05,
    ),
    parameter(
        "learning_rate_init", "Tasa de aprendizaje inicial (MLP)", "mlp", 0.0005, "number",
        "Escala inicial de actualización de pesos para el optimizador Adam.",
        "Valores altos aceleran el descenso inicial pero favorecen oscilaciones y sobreajuste temprano.",
        "0,0005 permite un aprendizaje gradual y estable a lo largo de las 30 épocas.",
        92, 102,
        "Con learning_rate_init=0,0005 la red desciende de manera progresiva y converge sin saltos bruscos.",
        code_file="mlp", minimum=0.00001, maximum=0.05, increment=0.0001,
    ),
    parameter(
        "batch_size", "Tamaño de lote (MLP)", "mlp", 64, "integer",
        "Cantidad de reseñas procesadas antes de cada actualización de pesos (~54 lotes por época sobre 3 398 filas).",
        "Lotes mayores estabilizan el gradiente pero hacen menos actualizaciones por época.",
        "Lotes más pequeños generan actualizaciones más frecuentes y ruidosas.",
        92, 102,
        "batch_size=64 agrupa 64 reseñas por paso de actualización dentro de cada época.",
        code_file="mlp", minimum=8, maximum=512, increment=8,
    ),
    parameter(
        "MLP_MAX_EPOCAS", "Máximo de épocas (MLP)", "mlp_manual", 30, "integer",
        "Límite de pasadas completas sobre las 3 398 reseñas de ajuste interno mediante partial_fit.",
        "Permite continuar entrenando si la pérdida de validación sigue mejorando.",
        "Limitarlo demasiado pronto impide que la red alcance su punto óptimo de validación.",
        103, 125,
        "En la corrida oficial se ejecutaron 30 épocas y la mejor pérdida de validación ocurrió en la época 29.",
        code_file="mlp", minimum=1, maximum=60, increment=1,
    ),
    parameter(
        "MLP_VAL_SIZE", "Fracción de validación interna", "mlp_manual", 0.15, "number",
        "Reserva el 15 % del entrenamiento oficial (600 reseñas) de forma estratificada para vigilar la pérdida sin tocar test.",
        "Más validación deja menos ejemplos para ajustar los pesos de la red.",
        "Menos validación da una estimación más variable de la mejor época.",
        103, 111,
        "El 15 % se toma únicamente de las 3 998 reseñas de train (600 filas), dejando intactas las 2 498 de test.",
        code_file="mlp", minimum=0.05, maximum=0.35, increment=0.05,
    ),
    parameter(
        "MLP_PACIENCIA", "Paciencia de parada temprana", "mlp_manual", 5, "integer",
        "Épocas consecutivas sin una mejora de al menos 0,0001 en val_loss antes de detener el bucle.",
        "Tolera más épocas sin mejora antes de parar.",
        "Detiene antes si la pérdida se estanca.",
        103, 146,
        "Con paciencia 5 y mejora mínima 0,0001 se conserva siempre la copia de pesos con menor log-loss de validación.",
        code_file="mlp", minimum=1, maximum=15, increment=1,
    ),
    parameter(
        "SEED", "Semilla global", "global", 42, "integer",
        "Semilla compartida para partición estratificada interna, inicialización del MLP y permutación por época.",
        "Otro entero selecciona otra secuencia aleatoria sin mejorar por sí mismo el modelo.",
        "Mantener 42 asegura reproducibilidad al comparar configuraciones.",
        29, 30,
        "Usamos semilla 42 en ambos cuadernos para que los experimentos sean reproducibles.",
        code_file="rl", minimum=0, maximum=10000, increment=1,
    ),
]

(ROOT / "hyperparameters.json").write_text(
    json.dumps(
        {
            "groups": [
                dict(id="tfidf", title="TF-IDF (compartido)", description="Vectorización aplicada igual en Regresión Logística y MLP."),
                dict(id="rl", title="Regresión Logística (ML)", description="Parámetros del Notebook 01 ajustado con fit."),
                dict(id="mlp", title="Perceptrón Multicapa (DL)", description="Parámetros regularizados del Notebook 02."),
                dict(id="mlp_manual", title="Control por épocas del MLP", description="Validación interna 85/15 y parada temprana sin tocar test."),
                dict(id="global", title="Reproducibilidad", description="Semilla compartida en ambos cuadernos."),
            ],
            "parameters": parameters,
            "experiment_notes": [
                "El laboratorio ejecuta entrenamiento real en Python sobre las 6 496 reseñas limpias con codificación 0, 1, 2 (sin -1).",
                "Las curvas del MLP muestran únicamente entrenamiento interno y validación interna; prueba (2 498) se evalúa solo al final.",
                "El paquete .joblib del dashboard nunca se sobrescribe con experimentos temporales del laboratorio.",
            ],
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

if __name__ == "__main__":
    print(f"Contenido actualizado: {len(stages)} etapas, {sum(len(s['steps']) for s in stages)} pasos y {len(parameters)} parámetros.")
