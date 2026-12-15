# Resumen de resultados

IoU y Dice en test: media ± desviación típica entre las 5 semillas, más mediana y rango. IoU entreno: el del final del entrenamiento.

## Tarea 1: U-Net completa

| Config. | c0 | skips | Parámetros | n semillas | IoU test (%) | IoU test mediana | IoU test mín – máx | Dice test (%) | IoU entreno mediana | t entreno medio (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 64 | 1111 | 31,043,521 | 5 | 91.94 ± 10.64 | 97.03 | 73.04 – 97.77 | 95.52 ± 6.24 | 99.17 | 49.5 |

## Tarea 2: reducción progresiva de canales

| Config. | c0 | skips | Parámetros | n semillas | IoU test (%) | IoU test mediana | IoU test mín – máx | Dice test (%) | IoU entreno mediana | t entreno medio (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| c0=64 | 64 | 1111 | 31,043,521 | 5 | 91.94 ± 10.64 | 97.03 | 73.04 – 97.77 | 95.52 ± 6.24 | 99.17 | 49.5 |
| c0=32 | 32 | 1111 | 7,765,985 | 5 | 96.31 ± 1.63 | 96.66 | 93.61 – 97.72 | 98.11 ± 0.85 | 98.95 | 20.2 |
| c0=16 | 16 | 1111 | 1,944,049 | 5 | 92.96 ± 2.26 | 92.37 | 90.01 – 95.84 | 96.34 ± 1.22 | 98.87 | 9.0 |
| c0=8 | 8 | 1111 | 487,289 | 5 | 77.29 ± 33.14 | 90.75 | 18.49 – 96.02 | 82.86 ± 28.97 | 97.94 | 5.3 |
| c0=4 | 4 | 1111 | 122,461 | 5 | 67.57 ± 25.64 | 78.47 | 26.97 – 91.74 | 78.04 ± 21.40 | 96.53 | 4.2 |
| c0=2 | 2 | 1111 | 30,935 | 5 | 14.58 ± 10.78 | 14.01 | 0.10 – 30.52 | 24.22 ± 16.48 | 18.84 | 4.0 |

## Tarea 3: ablación progresiva de skips (c0=64)

### Eliminando de la más profunda a la más superficial

| Config. | c0 | skips | Parámetros | n semillas | IoU test (%) | IoU test mediana | IoU test mín – máx | Dice test (%) | IoU entreno mediana | t entreno medio (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 skips | 64 | 1111 | 31,043,521 | 5 | 91.94 ± 10.64 | 97.03 | 73.04 – 97.77 | 95.52 ± 6.24 | 99.17 | 49.5 |
| 3 skips | 64 | 1110 | 28,684,225 | 5 | 93.53 ± 3.24 | 94.68 | 88.43 – 96.52 | 96.63 ± 1.75 | 99.21 | 47.5 |
| 2 skips | 64 | 1100 | 28,094,401 | 5 | 96.16 ± 1.70 | 96.12 | 93.67 – 98.04 | 98.04 ± 0.89 | 99.06 | 46.0 |
| 1 skips | 64 | 1000 | 27,946,945 | 5 | 93.02 ± 3.09 | 92.63 | 89.18 – 97.74 | 96.36 ± 1.65 | 98.64 | 44.4 |
| 0 skips | 64 | 0000 | 27,910,081 | 5 | 79.90 ± 7.24 | 81.32 | 70.65 – 90.12 | 88.69 ± 4.47 | 90.91 | 41.9 |

### Eliminando de la más superficial a la más profunda

| Config. | c0 | skips | Parámetros | n semillas | IoU test (%) | IoU test mediana | IoU test mín – máx | Dice test (%) | IoU entreno mediana | t entreno medio (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 skips | 64 | 1111 | 31,043,521 | 5 | 91.94 ± 10.64 | 97.03 | 73.04 – 97.77 | 95.52 ± 6.24 | 99.17 | 49.5 |
| 3 skips | 64 | 0111 | 31,006,657 | 5 | 95.74 ± 1.20 | 96.01 | 93.83 – 97.12 | 97.82 ± 0.63 | 98.91 | 46.5 |
| 2 skips | 64 | 0011 | 30,859,201 | 5 | 95.04 ± 1.91 | 96.28 | 92.61 – 96.62 | 97.45 ± 1.01 | 98.25 | 45.1 |
| 1 skips | 64 | 0001 | 30,269,377 | 5 | 91.80 ± 3.43 | 92.59 | 85.98 – 94.62 | 95.70 ± 1.90 | 95.69 | 43.6 |
| 0 skips | 64 | 0000 | 27,910,081 | 5 | 79.90 ± 7.24 | 81.32 | 70.65 – 90.12 | 88.69 ± 4.47 | 90.91 | 41.9 |

Dispositivo(s): NVIDIA GeForce RTX 4050 Laptop GPU. Total de ejecuciones: 65.
