# EduRABSA · Guía de estudio

Aplicación local para estudiar el caso original, la réplica y el dashboard. Se instala en **Grupo8_FinCiclo_MineriaDatos/Estudio**, al lado de Codigos, Dataset y Dashboard. Reutiliza esos archivos y no copia el dataset ni reemplaza los modelos guardados.

## Abrir y cerrar

1. Instala las dependencias si el entorno todavía no las tiene: `python -m pip install -r requirements.txt`.
2. Doble clic en **iniciar_estudio.bat**. Abre http://127.0.0.1:5002 cuando el servidor responde.
3. Para detenerlo: **cerrar_estudio.bat**. El dashboard de predicción del puerto 5001 funciona por separado.

También se puede ejecutar `python app.py` desde esta carpeta. En ese caso, Ctrl+C detiene el servidor de esa consola. Los mensajes del iniciador quedan en servidor.log y servidor-error.log.

## Contenido

- Nueve etapas, treinta pasos guiados, fragmentos con números de línea reales y guiones para exponer.
- Lectura de los CSV originales y del resultado de limpieza; se muestran los cuatro descartes y sus causas.
- Seis reglas originales de anotación, con la diferencia entre ASQE y sentimiento general de la reseña.
- Inspector de limpieza, tokenización, unigramas, bigramas, vocabulario y pesos TF-IDF reales.
- Explicación de los 26 hiperparámetros, controles y valores implícitos de la réplica.
- Matrices 3×3 seleccionables y conversión One-vs-Rest para entender VP, VN, FP y FN.
- Métricas calculadas desde matrices y ROC de los modelos guardados, con umbrales y AUC por clase.
- Figuras originales del proyecto y preguntas por etapa.
- Laboratorio que entrena realmente Regresión Logística o MLP sobre todas las reseñas depuradas y compara con el modelo original.

## Laboratorio real

Los experimentos usan 3 998 reseñas de entrenamiento y 2 498 de prueba. No hay datos ficticios ni muestreo oculto. Cada experimento vuelve a ajustar TF-IDF sobre train y entrena el modelo elegido. En MLP se conserva la mejor época según el log-loss de validación; el test solo se observa. El indicador de LR no inventa un porcentaje de progreso.

Los candidatos, su historial y sus resultados quedan en memoria. Se puede descargar un JSON con la configuración, métricas, matrices y ROC. Solo se permite un entrenamiento simultáneo. La cancelación se aplica en el siguiente punto seguro; un ajuste LR debe terminar antes de poder cancelarse.

La guía reproduce el orden del notebook: TF-IDF se ajusta sobre todo train antes de separar la validación de MLP. Las métricas finales de train incluyen los registros de validación; las curvas de entrenamiento de MLP usan solo el subconjunto de ajuste. Estas limitaciones se explican en la interfaz. Probar muchas configuraciones y elegirlas por test convierte esa comparación en exploratoria.

El ajuste de semilla, hilos y versión ayuda a reproducir, pero no garantiza cifras idénticas entre cualquier biblioteca o equipo.

## Mantenimiento

- `app.py`: rutas de la guía, archivos y datos.
- `project.py`: lectura de fuentes, limpieza, inspección de datos y modelos originales.
- `lab.py`: entrenamiento real, validación de parámetros y trabajos en segundo plano.
- `content/curriculum.json`: índice del recorrido.
- `content/etapas/`: un archivo JSON por etapa, con sus pasos, explicaciones, guiones, preguntas y referencias de línea.
- `content/hyperparameters.json`: explicación individual de parámetros y controles.
- `content/build_content.py`: generador de ambos archivos de contenido. No lo ejecutes después de editar manualmente los JSON sin trasladar tus cambios al generador.
- `static/js/study.js`, `parameters.js`, `laboratory.js`, `learning.js`, `visuals.js`, `utils.js`, `app.js`: funciones separadas por objetivo.
- `static/css/`: estilos separados de estructura, estudio, laboratorio y visualizaciones.

Si modificas los archivos de entrenamiento o del dashboard, revisa las referencias de línea de los pasos. El notebook no contiene los resultados serializados de cada época; la curva histórica original se muestra como la figura guardada. Las curvas interactivas por época proceden de experimentos nuevos realizados en el laboratorio.

Esta versión funciona en el equipo. No se publicó un servidor de entrenamiento en Internet.
