# Berrutti full eval: CRAFT base con mejoras vs CRAFT con DDI

Fecha: 2026-05-11

## Objetivo

Comparar `CRAFT base con mejoras` y `CRAFT con DDI` en Berrutti con el mismo protocolo full. No se usan metricas fast del entrenamiento para decidir.

## Protocolo de evaluacion

Todos los resultados de esta comparacion usan el mismo protocolo:

```text
Dataset       Berrutti
Split         all
Muestras      175
Modo          single_resize
canvas_size   2240
mag_ratio     1.75
Evaluador     LineCoverageEvaluator
```

Checkpoints comparados:

```text
CRAFT base con mejoras    training/phase2/exp/icdar2015_full_guarded/best_checkpoint.pth
CRAFT con DDI             training/phase6/exp/ddi_static_mix_dual_ddi_icdar_preserve/last_checkpoint.pth
```

Resultados crudos guardados:

```text
reports/phase2_vs_phase6_berrutti_full_fair/summary_single_resize.json
reports/phase2_vs_phase6_berrutti_full_fair/phase2_best_single_resize.json
reports/phase2_vs_phase6_berrutti_full_fair/phase6_final_single_resize.json
```

## Figuras principales

![Metricas principales](assets/metrics_bars.png)

![Deltas CRAFT con DDI vs CRAFT base con mejoras](assets/delta_bars.png)

![Predicciones y tiempo](assets/predictions_time.png)

## Resultados

| Modelo | Checkpoint | Precision | Recall | Hmean | Predicciones | Tiempo |
|---|---:|---:|---:|---:|---:|---:|
| CRAFT base con mejoras | seleccionado | 0.9981 | 0.8721 | 0.9309 | 54547 | 338.0s |
| CRAFT con DDI | seleccionado | 0.9989 | 0.8443 | 0.9151 | 64280 | 375.6s |

```text
Delta: CRAFT con DDI - CRAFT base con mejoras

Precision    Recall     Hmean     Predicciones    Tiempo
+0.0007      -0.0277    -0.0157   +9733           +37.5s
```

## Interpretacion

La precision es practicamente igual (`0.9981` vs `0.9989`). La diferencia esta en recall. En `LineCoverageEvaluator`, menor recall significa que menos lineas quedan suficientemente cubiertas por las detecciones.

Visualmente `CRAFT con DDI` puede parecer mas limpio o mas local, pero la metrica de linea penaliza si las cajas no cubren suficiente ancho de cada linea.

## Calculo de metricas en Berrutti

Berrutti tiene anotaciones a nivel de linea, no a nivel de palabra. Por eso esta evaluacion no usa IoU palabra-a-palabra. Usa `LineCoverageEvaluator`.

Parametros usados por defecto:

```text
pred_inside_constraint              0.50
line_horizontal_coverage_constraint 0.25
area_precision_constraint           0.50
```

Definicion operacional:

```text
GT care:
  Linea Berrutti valida que no esta marcada como ignore.

DET care:
  Word box predicha valida que no cae mayormente sobre una region ignore.
  Si overlap(pred, GT_ignore) / area(pred) > 0.50, esa prediccion no cuenta.

Prediccion candidata para una linea:
  Una word box predicha intersecta una linea GT y:
  area(interseccion) / area(prediccion) >= 0.50.
  Es decir, al menos la mitad de la caja predicha debe estar dentro de esa linea.

Linea GT detectada:
  Para todas las predicciones candidatas de esa linea:
  1. se toman sus intervalos horizontales [x_min, x_max];
  2. se recortan a los limites horizontales de la linea GT;
  3. se fusionan intervalos solapados;
  4. se calcula cobertura = largo_horizontal_fusionado / ancho_linea_GT.

  Si cobertura >= 0.25, la linea GT cuenta como detectada.
```

Con esa definicion:

```text
TP de recall:
  Linea GT care detectada.

FN de recall:
  Linea GT care no detectada.

TP de precision:
  Prediccion DET care que fue candidata para alguna linea GT.

FP de precision:
  Prediccion DET care que no fue candidata para ninguna linea GT.
```

Metricas agregadas en todo el dataset:

```text
recall    = lineas_GT_detectadas / lineas_GT_care
precision = predicciones_matched / predicciones_care
hmean     = 2 * precision * recall / (precision + recall)
```

Implicacion: un modelo puede verse mejor localmente, con heatmaps mas limpios, pero perder recall si sus cajas quedan fragmentadas, si cubren menos de 25% del ancho de una linea, o si muchas cajas quedan apenas fuera de la linea y no pasan el criterio de 50% dentro.

## Figuras

Ejemplos cualitativos existentes. Comparan artefactos visuales previos de las mismas dos familias de modelos; ilustran patrones visuales, pero no son exactamente los mismos checkpoints de la tabla full.

Leyenda para overlays de cajas:

```text
Celeste    linea GT Berrutti
Rojo       word box predicha por CRAFT
Naranja    region ampliada en la vista global
```

En las vistas globales y en los recortes ampliados superiores se muestra solo el GT de lineas. Las predicciones de palabras aparecen unicamente en paneles especificos de modelo.

### Micro-zooms de 2 palabras

![Micro-zoom Berrutti 1](assets/high_r0126_0308_micro_words_zoom.png)

![Micro-zoom Berrutti 2](assets/high_r0795_2051_micro_words_zoom.png)

![Micro-zoom Berrutti 3](assets/high_r0814_1006_micro_words_zoom.png)

![Micro-zoom Berrutti 4](assets/high_r1713_718_micro_words_zoom.png)

![Micro-zoom Berrutti 5](assets/medium_r0114_0206_micro_words_zoom.png)

![Micro-zoom Berrutti 6](assets/medium_r0438_1773_micro_words_zoom.png)

![Micro-zoom Berrutti 7](assets/medium_r1060_190_micro_words_zoom.png)

![Micro-zoom Berrutti 8](assets/low_r0111_0899_micro_words_zoom.png)

![Micro-zoom Berrutti 9](assets/low_r0643_0356_micro_words_zoom.png)

![Micro-zoom Berrutti 10](assets/low_r629_1710_1975_micro_words_zoom.png)

### Zooms de regiones de texto

![Zoom ejemplo Berrutti 1](assets/high_r0126_0308_zoom_montage.png)

![Zoom ejemplo Berrutti 2](assets/high_r0795_2051_zoom_montage.png)

![Zoom ejemplo Berrutti 3](assets/high_r0814_1006_zoom_montage.png)

![Zoom ejemplo Berrutti 4](assets/high_r1713_718_zoom_montage.png)

![Zoom ejemplo Berrutti 5](assets/medium_r0114_0206_zoom_montage.png)

![Zoom ejemplo Berrutti 6](assets/medium_r0438_1773_zoom_montage.png)

![Zoom ejemplo Berrutti 7](assets/medium_r1060_190_zoom_montage.png)

![Zoom ejemplo Berrutti 8](assets/low_r0111_0899_zoom_montage.png)

![Zoom ejemplo Berrutti 9](assets/low_r0643_0356_zoom_montage.png)

![Zoom ejemplo Berrutti 10](assets/low_r629_1710_1975_zoom_montage.png)

### Vistas completas

![Ejemplo Berrutti 1](assets/example_high_r0126_0308_montage.png)

![Ejemplo Berrutti 2](assets/example_high_r0795_2051_montage.png)

## Veredicto

Para Berrutti, con la evidencia actual:

```text
Mejor modelo evaluado      CRAFT base con mejoras
Mejor Hmean                0.9309
CRAFT con DDI              Hmean 0.9151
Brecha DDI                 -0.0157 Hmean
Problema principal         Recall / cobertura de lineas
```

`CRAFT con DDI` no supera a `CRAFT base con mejoras` en Berrutti. La mejora pendiente no es precision, sino cobertura de lineas.
