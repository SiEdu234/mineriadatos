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
            "Ejecutar 30 épocas y saber explicar las curvas de Accuracy y Pérdida",
            121,
            155,
            [
                "El ciclo ejecuta hasta 30 épocas con partial_fit. Una época significa que la red neuronal revisó una vez completa las 3 398 reseñas de ajuste interno y fue actualizando sus pesos en lotes de 64.",
                "En la gráfica de la izquierda (Accuracy) el eje X son las épocas (1 a 30) y el eje Y es el porcentaje de aciertos (más arriba es mejor). Validación sube desde 0,5500 en la época 1 hasta estabilizarse en 0,7167 en la época 29.",
                "En la gráfica de la derecha (Pérdida Log-loss) el eje Y mide qué tan equivocadas son las probabilidades que predice la red (más abajo es mejor; 0 sería cero error). Si hubiera sobreajuste, la línea naranja (validación) rebotaría hacia arriba en forma de U mientras la verde sigue bajando. En nuestro modelo final, validación baja suavemente desde 1,0619 hasta 0,6324 sin rebotar.",
                "Solo aparecen dos líneas: Entrenamiento interno (3 398) y Validación interna (600). Las 2 498 reseñas de prueba (test) no se grafican aquí porque permanecen cerradas hasta el final.",
            ],
            "En las curvas del MLP el eje horizontal son las épocas. En accuracy buscamos que ambas líneas suban; en pérdida log-loss buscamos que ambas bajen y se estabilicen sin que validación vuelva a subir. Como la línea naranja de validación baja de 1,0619 a 0,6324 sin rebotar, demostramos que el modelo converge sin sobreajuste y elegimos la época 29 sin haber tocado el conjunto de prueba.",
            [
                "El conjunto de prueba (2 498) solo se evalúa al final con los pesos guardados de la época 29.",
                "Señal de sobreajuste: entrenamiento baja casi a 0 pero validación rebota hacia arriba. Señal de buena convergencia: validación baja y se queda plana en su mínimo.",
            ],
            code_file="mlp",
        ),
    ],
    questions=[
        question("¿Cuál es exactamente la división de datos en entrenamiento, validación y prueba?", "De las 6 496 reseñas limpias: 3 998 son entrenamiento oficial (61,5 %) y 2 498 son prueba oficial (38,5 %). En el MLP, el entrenamiento oficial se subdivide internamente en 3 398 de ajuste (52,3 % del total) y 600 de validación interna (9,2 % del total)."),
        question("¿Qué mide la curva de pérdida (Log-loss) y cómo se nota si hay sobreajuste?", "Log-loss mide qué tan equivocadas son las probabilidades del modelo: mientras más baja, mejor. Si hay sobreajuste, la línea de entrenamiento sigue bajando hacia 0 pero la de validación empieza a subir de nuevo (rebote). En nuestro MLP final, validación baja de 1,0619 a 0,6324 y se estabiliza sin rebotar."),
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
                "En la matriz de confusión 3x3 del documento, las filas representan la etiqueta real (Negativo 0, Neutral 1, Positivo 2) y las columnas la etiqueta que predijo el modelo.",
                "La diagonal principal concentra los aciertos: Regresión Logística acierta 465 negativos, 322 neutrales y 1 020 positivos (1 807 de 2 498 = 72,34 %). MLP acierta 457 negativos, 212 neutrales y 1 159 positivos (1 828 de 2 498 = 73,18 %).",
                "Fuera de la diagonal están los errores. El error más grave es clasificar una crítica negativa como positiva: Regresión Logística comete 46 de esos casos, mientras MLP comete 94 (más del doble), además de recuperar menos reseñas neutrales (212 frente a 322).",
            ],
            "En la matriz de confusión 3 por 3 las filas son el sentimiento real y las columnas el predicho. Aunque MLP acierta más reseñas positivas en la diagonal (1 159 frente a 1 020), comete más del doble de errores graves de negativo hacia positivo (94 frente a 46) y acierta menos neutrales que Regresión Logística.",
            [
                "En el panel interactivo de abajo puedes hacer clic en cada celda de la matriz 3x3 para leer exactamente qué significa ese número.",
            ],
            code_file="mlp",
        ),
        step(
            "Cómo explicar las curvas ROC (ejes, esquina superior izquierda, diagonal y AUC)",
            280,
            299,
            [
                "Como tenemos 3 clases, graficamos una curva ROC por clase (One-vs-Rest: Negativo frente al resto, Neutral frente al resto y Positivo frente al resto) usando las probabilidades que entrega el modelo.",
                "Eje horizontal (X): Tasa de Falsos Positivos (FPR), es decir, cuántas falsas alarmas comete el modelo. Más a la izquierda (cerca de 0) significa menos equivocaciones; moverse a la derecha significa aceptar más falsas alarmas.",
                "Eje vertical (Y): Tasa de Verdaderos Positivos (TPR o Recall), es decir, qué porcentaje de las reseñas reales de esa clase logró detectar. Más arriba (cerca de 1) significa que atrapa más casos reales.",
                "Posición ideal: mientras más se acerque la curva a la esquina superior izquierda (0, 1), mejor separa esa clase (muchos aciertos con muy pocas falsas alarmas). Si la curva se acerca a la diagonal punteada del centro (AUC = 0,50), el modelo estaría adivinando al azar.",
                "En nuestros resultados de prueba, Negativo (~0,91) y Positivo (~0,91) se pegan muy bien a la esquina superior izquierda en ambos modelos, mientras Neutral (~0,80) queda algo más cerca de la diagonal por los comentarios mixtos de la Regla R6.",
            ],
            "En la curva ROC, el eje X mide las falsas alarmas y el eje Y mide las detecciones reales. Mientras más pegada esté la curva a la esquina superior izquierda, mejor distingue el modelo esa clase; la línea diagonal punteada significa adivinar al azar (0,50). En nuestro proyecto, negativo y positivo superan 0,90 de AUC en ambos modelos, mientras neutral queda cerca de 0,80 por la ambigüedad de la Regla R6.",
            [
                "AUC es el área bajo la curva (entre 0 y 1) y resume todo el recorrido de la línea; recuerda que AUC NO es lo mismo que Accuracy.",
                "No hace falta curva ROC de entrenamiento porque la generalización se evalúa en prueba (en entrenamiento basta el AUC macro de la tabla).",
            ],
            code_file="mlp",
        ),
    ],
    questions=[
        question("¿Cuál modelo es mejor y por qué eligieron Regresión Logística para el dashboard?", "Regresión Logística obtuvo el mayor F1 macro en prueba (0,6889 frente a 0,6664 del MLP), mejor recall macro (0,6978 frente a 0,6609) y redujo a la mitad los errores graves de clasificar una crítica negativa como positiva (46 frente a 94)."),
        question("¿Cómo se interpreta una curva ROC: qué significa cada eje y qué es mejor?", "El eje X (horizontal) mide la tasa de falsos positivos (falsas alarmas) y el eje Y (vertical) mide la tasa de verdaderos positivos (casos reales detectados). Mientras más se acerque la curva a la esquina superior izquierda (0, 1), mejor es el modelo; si se acerca a la diagonal punteada (0,50), equivale a adivinar al azar."),
        question("¿Por qué la clase neutral tiene el F1 y el AUC más bajos en ambos algoritmos?", "Porque según la Regla R6 de EduRABSA, neutral incluye tanto sentimientos débiles como reseñas mixtas con elogios y críticas simultáneas, algo difícil de separar usando solo frecuencias TF-IDF."),
        question("¿Hace falta incluir curva ROC de entrenamiento?", "No. Las curvas ROC y la matriz de confusión se reportan sobre prueba (test) para evaluar generalización en datos no vistos; para entrenamiento ya se reporta el AUC macro en la tabla comparativa (0,9820 y 0,9765)."),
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
    # --- TF-IDF (compartido en ambos códigos) ---
    parameter(
        "max_features", "Tamaño máximo del vocabulario", "tfidf", 5000, "integer",
        "Es la cantidad máxima de palabras sueltas y pares de palabras que el modelo aprende a reconocer. En lugar de guardar decenas de miles de términos raros, nos quedamos con los 5 000 más frecuentes y útiles, exactamente iguales para Regresión Logística y MLP.",
        "Si lo subes (por ejemplo a 10 000), entran palabras más raras: consume más memoria y hace más fácil que el MLP memorice el entrenamiento.",
        "Si lo bajas demasiado (por ejemplo a 500), el modelo se vuelve más rápido pero pierde vocabulario importante para distinguir críticas y elogios.",
        71, 77,
        "max_features=5000 limita el diccionario a las 5 000 palabras y pares de palabras más representativos para ambos modelos.",
        code_file="rl", minimum=100, maximum=10000, increment=100,
    ),
    parameter(
        "ngram_range", "Palabras sueltas y pares consecutivos (n-gramas)", "tfidf", [1, 2], "select",
        "Le indica al vectorizador que lea tanto palabras individuales (unigramas, como 'good') como pares de dos palabras seguidas (bigramas, como 'not good' o 'no help'). Sin bigramas, el modelo no vería juntas la negación y el adjetivo.",
        "Si subes a (1, 3) agrega grupos de tres palabras (trigramas), lo que multiplica mucho el número de combinaciones poco repetidas.",
        "Si lo bajas a (1, 1) solo mira palabras sueltas y pierde frases cortas clave como 'not clear' o 'very helpful'.",
        71, 77,
        "Usamos ngram_range=(1, 2) en ambos códigos para capturar palabras sueltas y pares de dos palabras, sobre todo negaciones como 'not good'.",
        code_file="rl", options=[[1, 1], [1, 2], [2, 2], [1, 3]],
    ),
    parameter(
        "min_df", "Mínimo de reseñas donde debe aparecer una palabra", "tfidf", 2, "integer",
        "Exige que una palabra o par de palabras aparezca en al menos 2 reseñas distintas de entrenamiento para entrar al vocabulario. Así descartamos errores de escritura o términos que solo escribió un único estudiante.",
        "Si lo subes (por ejemplo a 10), filtras más ruido, pero puedes borrar expresiones reales que usan pocos estudiantes.",
        "Si lo bajas a 1, entra cualquier palabra que apareció una sola vez, lo que facilita que el modelo memorice ejemplos aislados.",
        71, 77,
        "min_df=2 elimina palabras que solo aparecen en una única reseña, limpiando errores de tipeo y ruido.",
        code_file="rl", minimum=1, maximum=30, increment=1,
    ),
    parameter(
        "max_df", "Máximo porcentaje de reseñas permitido por palabra", "tfidf", 0.95, "number",
        "Descarta automáticamente palabras demasiado repetidas que aparecen en más del 95 % de todas las reseñas, porque si una palabra está en casi todos los textos no ayuda a distinguir si una opinión es positiva o negativa.",
        "Si lo acercas a 1,0, dejas pasar palabras que están en prácticamente todas las reseñas y aportan poco valor.",
        "Si lo bajas demasiado (por ejemplo a 0,50), podrías borrar palabras frecuentes pero útiles del contexto universitario.",
        71, 77,
        "max_df=0,95 excluye términos presentes en más del 95 % de las reseñas porque no ayudan a diferenciar polaridades.",
        code_file="rl", minimum=0.5, maximum=1.0, increment=0.05,
    ),
    parameter(
        "sublinear_tf", "Suavizar palabras repetidas muchas veces", "tfidf", True, "boolean",
        "Aplica una escala logarítmica (1 + log de la frecuencia) para que repetir la misma palabra 10 veces en una reseña no valga 10 veces más que decirla una vez. Evita que un texto muy repetitivo domine la puntuación.",
        "Activado (True): la primera aparición pesa fuerte y las repeticiones extra suman menos, dando puntuaciones más equilibradas.",
        "Desactivado (False): cuenta las repeticiones tal cual (10 veces pesa exactamente el décuplo que 1 vez).",
        71, 77,
        "sublinear_tf=True suaviza el peso de las palabras muy repetidas dentro de una misma reseña.",
        code_file="rl", options=[True, False],
    ),
    parameter(
        "stop_words", "Conservación de palabras comunes y negaciones", "tfidf", None, "select",
        "En scikit-learn, si no pasamos lista de stopwords queda en None. En este proyecto lo dejamos en None a propósito: las listas estándar de stopwords en inglés borran palabras como 'not', 'no' o 'never', lo que arruinaría el análisis de sentimientos.",
        "Si se activara 'english', frases negativas como 'not good' perderían el 'not' y el modelo las leería como 'good' (positivas).",
        "Dejarlo en None conserva todas las negaciones y, junto con ngram_range=(1, 2), permite detectar 'not good' o 'no feedback'.",
        71, 79,
        "No eliminamos stopwords (queda en None) porque en análisis de sentimientos quitar 'not' o 'no' invierte el significado de la reseña.",
        code_file="rl", options=[None, "english"], editable=False,
    ),
    # --- Regresión Logística (Notebook 01 - ML) ---
    parameter(
        "C", "Control de regularización (inverso) en Regresión Logística", "rl", 1.0, "number",
        "Controla qué tan libre es el modelo para darle pesos grandes a ciertas palabras. Funciona al revés de alpha: un C más pequeño frena más al modelo (más regularización); un C más grande lo deja ajustarse más a los datos de entrenamiento.",
        "Si subes C (por ejemplo a 5 o 10), el modelo se ajusta más fuerte al entrenamiento, pero puede memorizar ruido.",
        "Si bajas C (por ejemplo a 0,1), frenas más los pesos para evitar sobreajuste, aunque si es muy pequeño el modelo queda demasiado simple.",
        87, 94,
        "C=1,0 es el punto equilibrado en Regresión Logística. Recuerda que funciona al revés que alpha en el MLP: menor C significa más freno al sobreajuste.",
        code_file="rl", minimum=0.01, maximum=20, increment=0.1,
    ),
    parameter(
        "class_weight", "Peso equilibrado entre las tres clases", "rl", "balanced", "select",
        "Como más de la mitad del dataset es Positivo (52,3 %), si no hacemos nada el modelo tiende a favorecer esa clase. Con 'balanced', equivocarse en una reseña Negativa o Neutral cuesta más durante el entrenamiento, obligando al modelo a prestarles atención.",
        "Con 'balanced', mejora el equilibrio entre las tres clases (mayor F1 macro) y se reducen a la mitad los errores graves de Negativo hacia Positivo.",
        "Con None, todas las reseñas pesan igual y el modelo favorece a la clase mayoritaria (Positivo) descuidando Neutral.",
        87, 94,
        "class_weight='balanced' compensa matemáticamente que haya más reseñas positivas sin inventar datos falsos.",
        code_file="rl", options=["balanced", None],
    ),
    parameter(
        "solver", "Algoritmo optimizador de Regresión Logística (lbfgs)", "rl", "lbfgs", "select",
        "El 'solver' es el motor matemático encargado de buscar los mejores pesos para las 5 000 palabras. L-BFGS (Limited-memory BFGS) es un método numérico rápido y preciso para problemas multiclase con matrices TF-IDF medianas como la nuestra.",
        "Cambiar a otros solvers como 'saga' suele ser útil solo para datasets gigantescos; en 3 998 filas 'lbfgs' converge en menos de un segundo.",
        "Mantener 'lbfgs' garantiza convergencia limpia y resultados reproducibles sobre las 3 clases (0, 1 y 2).",
        87, 94,
        "Usamos solver='lbfgs' porque es el optimizador estándar y eficiente de scikit-learn para encontrar los pesos óptimos de Regresión Logística multiclase.",
        code_file="rl", options=["lbfgs"], editable=False,
    ),
    parameter(
        "max_iter", "Máximo de pasos del optimizador (RL)", "rl", 1000, "integer",
        "Es el límite máximo de pasos que le damos al algoritmo lbfgs para terminar de ajustar los pesos. En nuestro dataset converge mucho antes de llegar a 1 000, así que este tope simplemente evita que se corte antes de tiempo.",
        "Subirlo solo da más margen si en otro dataset más complejo apareciera un aviso de falta de convergencia.",
        "Bajarlo demasiado (por ejemplo a 20) cortaría el entrenamiento a medias antes de encontrar buenos pesos.",
        87, 94,
        "max_iter=1000 le da margen suficiente a lbfgs para converger por completo; no es lo mismo que las épocas del MLP.",
        code_file="rl", minimum=10, maximum=2000, increment=10,
    ),
    parameter(
        "random_state (RL)", "Semilla de reproducibilidad en Regresión Logística", "rl", 42, "integer",
        "Fija el generador interno de números aleatorios en el valor SEED (42) para que, si otra persona ejecuta el Notebook 01 en otra computadora, obtenga exactamente las mismas métricas.",
        "Cambiar el número (por ejemplo a 7 o 99) solo cambia la secuencia aleatoria inicial sin mejorar por sí mismo el modelo.",
        "Dejarlo fijo en 42 permite verificar y defender nuestras tablas sin variaciones inesperadas.",
        87, 94,
        "Fijamos random_state=42 en Regresión Logística para asegurar que los resultados sean siempre reproducibles.",
        code_file="rl", minimum=0, maximum=10000, increment=1, editable=False,
    ),
    # --- Perceptrón Multicapa (Notebook 02 - DL) ---
    parameter(
        "hidden_layer_sizes", "Capas ocultas y neuronas de la red (MLP)", "mlp", [32, 16], "select",
        "Define la estructura interna de la red neuronal: dos capas ocultas, la primera con 32 neuronas y la segunda con 16. Cada neurona combina señales de las 5 000 palabras TF-IDF para detectar patrones de sentimiento. La redujimos desde (64, 32) porque con tantas neuronas memorizaba demasiado rápido.",
        "Poner más neuronas, como (64, 32) o (128, 64), crea muchos más pesos que ajustar y hace que la red sobreajuste con nuestras 3 398 reseñas.",
        "Poner menos neuronas simplifica aún más la red y frena el sobreajuste, aunque con muy pocas podría perder capacidad de aprendizaje.",
        92, 102,
        "Usamos dos capas ocultas de 32 y 16 neuronas: suficiente para aprender patrones no lineales pero lo bastante compacta para no memorizar el entrenamiento.",
        code_file="mlp", options=[[32], [32, 16], [64, 32], [128, 64]],
    ),
    parameter(
        "activation", "Función de activación ReLU (MLP)", "mlp", "relu", "select",
        "Es la regla matemática que aplica cada neurona a su resultado antes de pasarlo a la siguiente capa. ReLU (Rectified Linear Unit) es muy sencilla: si el número calculado es positivo lo deja pasar igual; si es negativo lo convierte en 0. Gracias a esto la red aprende relaciones no lineales (más allá de una simple línea recta) y entrena rápido.",
        "Otras activaciones como 'tanh' o 'logistic' (sigmoide) comprimen los números entre límites fijos y suelen entrenar más lento en redes con varias capas.",
        "ReLU es el estándar actual en aprendizaje profundo porque evita que el aprendizaje se estanque y funciona muy bien con texto TF-IDF.",
        92, 102,
        "activation='relu' es la regla de cada neurona: deja pasar valores positivos y vuelve cero los negativos, permitiendo que la red aprenda relaciones no lineales con rapidez.",
        code_file="mlp", options=["relu", "tanh", "logistic"], editable=False,
    ),
    parameter(
        "solver (MLP)", "Optimizador Adam de la red neuronal", "mlp", "adam", "select",
        "Adam (Adaptive Moment Estimation) es el algoritmo que va corrigiendo los pesos de la red neuronal después de cada lote de 64 reseñas. A diferencia de dar siempre pasos del mismo tamaño, Adam ajusta automáticamente el ritmo de cada peso según cómo viene cambiando el error, por eso converge de forma estable.",
        "Usar 'sgd' (descenso de gradiente simple) requiere calibrar manualmente muchos detalles y suele tardar más épocas en estabilizarse.",
        "Adam es el optimizador más usado en Deep Learning para lotes pequeños porque combina rapidez y estabilidad.",
        92, 102,
        "Usamos solver='adam' porque adapta automáticamente el tamaño de actualización de cada peso en cada lote de 64 reseñas, logrando una convergencia estable.",
        code_file="mlp", options=["adam", "sgd"], editable=False,
    ),
    parameter(
        "alpha", "Regularización L2 (freno al sobreajuste en MLP)", "mlp", 0.4, "number",
        "Es una penalización matemática que impide que los pesos de las neuronas crezcan demasiado. En términos simples, evita que la red 'se aprenda de memoria' palabras específicas de entrenamiento. Subirlo de 0,01 a 0,4 fue el cambio clave que eliminó el sobreajuste.",
        "Si lo subes demasiado (por ejemplo a 1,5 o más), frena tanto a la red que deja de aprender y predice casi todo como Positivo (subajuste).",
        "Si lo bajas demasiado (como 0,01 al inicio), la red memoriza el entrenamiento en pocas épocas y la pérdida de validación rebota hacia arriba.",
        92, 102,
        "alpha=0,4 aplica regularización L2 para que los pesos no crezcan sin control; ese ajuste hizo que la pérdida de validación bajara suavemente hasta 0,6324 sin rebotar.",
        code_file="mlp", minimum=0, maximum=2.0, increment=0.05,
    ),
    parameter(
        "learning_rate_init", "Tasa de aprendizaje inicial (tamaño de paso)", "mlp", 0.0005, "number",
        "Controla qué tan grande es cada corrección que hace Adam sobre los pesos de la red. Imagina bajar una montaña hacia el menor error: un paso muy grande te hace pasarte y rebotar; un paso moderado (0,0005) te permite bajar con calma hasta el fondo.",
        "Si lo subes (por ejemplo a 0,005 o 0,01), la red cambia los pesos muy brusco, genera saltos en las curvas y sobreajusta antes.",
        "Si lo bajas demasiado (por ejemplo a 0,00001), la red aprende tan lento que en 30 épocas apenas avanza.",
        92, 102,
        "Bajamos learning_rate_init a 0,0005 para que la red aprenda de forma gradual y estable a lo largo de las 30 épocas sin dar saltos bruscos.",
        code_file="mlp", minimum=0.00001, maximum=0.05, increment=0.0001,
    ),
    parameter(
        "batch_size", "Tamaño de lote de reseñas por actualización", "mlp", 64, "integer",
        "En lugar de esperar a leer las 3 398 reseñas para corregir los pesos una sola vez, la red las lee en paquetes (lotes) de 64 reseñas y actualiza los pesos tras cada paquete (~54 actualizaciones en cada época).",
        "Lotes más grandes (por ejemplo 256) hacen menos actualizaciones por época y un avance más lento pero suave.",
        "Lotes más pequeños (por ejemplo 16) actualizan más veces por época pero con más ruido entre paso y paso.",
        92, 102,
        "batch_size=64 significa que la red procesa bloques de 64 reseñas antes de ajustar sus pesos con Adam.",
        code_file="mlp", minimum=8, maximum=512, increment=8,
    ),
    parameter(
        "early_stopping", "Parada temprana automática interna (desactivada a propósito)", "mlp", False, "boolean",
        "Le indica a MLPClassifier si debe crear su propia parada temprana oculta dentro de fit(). La dejamos en False a propósito porque en nuestro Notebook 02 controlamos nosotros mismos el ciclo con partial_fit, nuestra validación interna de 600 reseñas y nuestro propio guardado de la mejor época para poder graficar las curvas reales.",
        "Si se pusiera en True dentro de partial_fit, interferiría con nuestro bucle manual y no nos dejaría registrar exactamente las mismas 600 reseñas de validación en cada época.",
        "En False nos da control total y transparente sobre las 30 épocas y la selección de la época 29.",
        92, 102,
        "Dejamos early_stopping=False en MLPClassifier porque implementamos nuestra propia parada temprana transparente por épocas con partial_fit sobre 600 reseñas de validación.",
        code_file="mlp", options=[False], editable=False,
    ),
    parameter(
        "random_state (MLP)", "Semilla de reproducibilidad en MLP", "mlp", 42, "integer",
        "Fija los pesos iniciales aleatorios de las neuronas usando SEED (42). Como una red neuronal siempre arranca con pesos al azar, fijar esta semilla garantiza que cada ejecución parta del mismo punto.",
        "Otro número genera otros pesos iniciales y ligeras variaciones en los decimales finales.",
        "Mantener 42 asegura que la época 29 y las tablas del informe coincidan exactamente con el código.",
        92, 102,
        "random_state=42 fija los pesos iniciales de la red neuronal para que el entrenamiento sea reproducible.",
        code_file="mlp", minimum=0, maximum=10000, increment=1, editable=False,
    ),
    # --- Control manual por épocas del MLP ---
    parameter(
        "MLP_MAX_EPOCAS", "Máximo de épocas (vueltas completas)", "mlp_manual", 30, "integer",
        "Define el máximo de veces completas que la red recorre las 3 398 reseñas de ajuste interno. En cada época medimos Accuracy y Log-loss en entrenamiento y validación para construir las gráficas.",
        "Subirlo permite seguir entrenando si la pérdida de validación todavía estuviera bajando.",
        "Bajarlo demasiado (por ejemplo a 5) cortaría el entrenamiento cuando la red todavía está aprendiendo.",
        103, 125,
        "Configuramos un máximo de 30 épocas y la mejor pérdida de validación (0,6324) se alcanzó en la época 29.",
        code_file="mlp", minimum=1, maximum=60, increment=1,
    ),
    parameter(
        "MLP_VAL_SIZE", "Porcentaje de validación interna (solo sobre train)", "mlp_manual", 0.15, "number",
        "Separa el 15 % del entrenamiento oficial (600 de las 3 998 reseñas) de forma estratificada (manteniendo la misma proporción de Negativo, Neutral y Positivo) para vigilar el error en cada época sin tocar jamás el conjunto de prueba (2 498).",
        "Subirlo da una validación más grande, pero deja menos reseñas para ajustar los pesos de la red.",
        "Bajarlo deja más datos para entrenar, pero la curva de validación se vuelve más inestable por tener pocos ejemplos.",
        103, 111,
        "Tomamos 15 % solo del entrenamiento oficial (600 reseñas) como validación interna; así el 38,5 % de prueba (2 498) queda intacto.",
        code_file="mlp", minimum=0.05, maximum=0.35, increment=0.05,
    ),
    parameter(
        "MLP_PACIENCIA", "Paciencia antes de detener el entrenamiento", "mlp_manual", 5, "integer",
        "Es la cantidad de épocas seguidas que esperamos sin ver una mejora real en la pérdida de validación antes de detener el entrenamiento. Aunque siga corriendo hasta cumplir la paciencia, siempre conservamos la copia de pesos de la mejor época.",
        "Más paciencia le da más oportunidades a la red si la pérdida se estanca temporalmente.",
        "Menos paciencia detiene el entrenamiento apenas la pérdida deja de mejorar.",
        103, 146,
        "Con paciencia de 5 épocas, si la pérdida de validación deja de mejorar durante 5 vueltas seguidas, el bucle se detiene y recupera la mejor copia de pesos.",
        code_file="mlp", minimum=1, maximum=15, increment=1,
    ),
    parameter(
        "MLP_MIN_DELTA", "Mejora mínima real en pérdida (min_delta)", "mlp_manual", 0.0001, "number",
        "En el código aparece como 1e-4 (0,0001). Exige que la pérdida de validación (log-loss) baje al menos 0,0001 respecto al mejor valor anterior para considerarla una mejora verdadera y reiniciar el contador de paciencia.",
        "Si se sube (por ejemplo a 0,01), solo acepta saltos grandes de mejora y detiene antes el entrenamiento.",
        "Si se baja a 0, cualquier cambio diminuto de decimales (como 0,000001) contaría como mejora aunque la curva ya esté plana.",
        103, 146,
        "MLP_MIN_DELTA=0,0001 (1e-4) evita que variaciones mínimas de decimales cuenten como mejora real al vigilar la pérdida de validación.",
        code_file="mlp", minimum=0.0, maximum=0.05, increment=0.0001, editable=False,
    ),
    # --- Global ---
    parameter(
        "SEED", "Semilla global compartida", "global", 42, "integer",
        "Número entero único (42) usado en ambos cuadernos para que la división interna 85/15, la mezcla de filas en cada época y los pesos iniciales sean siempre los mismos al volver a ejecutar.",
        "Cambiarlo por otro número entero cambia el orden aleatorio del experimento, pero no hace mejor ni peor al algoritmo.",
        "Mantener SEED=42 en ambos notebooks asegura que cualquier revisor obtenga exactamente los mismos resultados del informe.",
        29, 30,
        "Usamos SEED=42 en los dos cuadernos para garantizar reproducibilidad total en las tablas y gráficas.",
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
