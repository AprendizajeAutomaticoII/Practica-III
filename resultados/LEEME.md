# Resultados

Los 65 entrenamientos se hicieron con `src/experimentos.py` en una NVIDIA RTX 4050 Laptop
(PyTorch 2.14.1 + CUDA 12.6). Cada configuración se entrenó con 5 semillas (42 a 46; la 42 es
la del notebook de clase), 50 épocas y los hiperparámetros del notebook de clase.

## Por dónde empezar

| Carpeta / fichero | Qué hay |
|---|---|
| `resumen/tabla_resumen.md` | Tabla con la media, la mediana y el rango de cada configuración, por tarea |
| `resumen/resumen.csv` | Las 65 ejecuciones, una por fila (IoU, Dice, pixel acc, TP/FP/FN, tiempos, VRAM) |
| `resumen/arquitectura_unet.txt` | `print(modelo)` de la U-Net completa y su número de parámetros |
| `figuras/` | Figura de segmentaciones de cada configuración (semilla 42) y de los casos raros |

## Una carpeta por tarea del enunciado

| Carpeta | Tarea |
|---|---|
| `1_unet_completa/` | Entrenar la U-Net de clase (c0=64, las 4 skips) |
| `2_reduccion_canales/c0_XX/` | Reducir los canales de todas las etapas: c0 = 32, 16, 8, 4, 2 |
| `3_ablacion_skips/<skips>_<descripción>/` | Quitar conexiones skip en la red completa |
| `4_casos_raros/` | Repetición con figura de las dos ejecuciones anómalas (no entran en el resumen) |

La U-Net completa (`1_unet_completa/`) es también el punto de partida de las tareas 2 y 3; no
se repite en sus carpetas.

**Cómo leer los skips**: el carácter i es la conexión del nivel i (nivel 1 = 512×512 … nivel
4 = 64×64). Por ejemplo, `1110_sin_nivel4` = todas menos la más profunda;
`1000_solo_nivel1` = solo la más superficial; `0000_sin_skips` = ninguna.

## Dentro de cada `semilla_XX/`

- `metricas.json`: métricas en test, parámetros, tiempo de entrenamiento, VRAM e inferencia.
- `historial.csv`: loss, pixel accuracy e IoU de entrenamiento de cada época.
- `pred.npz` (solo semilla 42): probabilidades del test en `uint8` (0–255).

Los pesos (`pesos.pth`) no están en el repositorio porque la red completa ocupa unos 124 MB.
