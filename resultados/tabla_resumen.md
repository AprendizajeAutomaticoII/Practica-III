# Resumen de resultados (media ± desviación típica entre semillas)

## Tarea 1: U-Net completa

| Config. | c0 | skips | Parámetros | n semillas | IoU test (%) | Dice test (%) | Pixel acc (%) | t entreno medio (s) |
|---|---|---|---|---|---|---|---|---|
| base | 64 | 1111 | 31,043,521 | 5 | 91.94 ± 10.64 | 95.52 ± 6.24 | 98.89 ± 1.47 | 49.5 |

## Tarea 2: reducción progresiva de canales

| Config. | c0 | skips | Parámetros | n semillas | IoU test (%) | Dice test (%) | Pixel acc (%) | t entreno medio (s) |
|---|---|---|---|---|---|---|---|---|
| c0=64 | 64 | 1111 | 31,043,521 | 5 | 91.94 ± 10.64 | 95.52 ± 6.24 | 98.89 ± 1.47 | 49.5 |
| c0=32 | 32 | 1111 | 7,765,985 | 5 | 96.31 ± 1.63 | 98.11 ± 0.85 | 99.49 ± 0.22 | 20.2 |
| c0=16 | 16 | 1111 | 1,944,049 | 5 | 92.96 ± 2.26 | 96.34 ± 1.22 | 99.02 ± 0.31 | 9.0 |
| c0=8 | 8 | 1111 | 487,289 | 5 | 77.29 ± 33.14 | 82.86 ± 28.97 | 86.94 ± 26.72 | 5.3 |
| c0=4 | 4 | 1111 | 122,461 | 5 | 67.57 ± 25.64 | 78.04 ± 21.40 | 90.99 ± 11.73 | 4.2 |
| c0=2 | 2 | 1111 | 30,935 | 5 | 14.58 ± 10.78 | 24.22 ± 16.48 | 40.86 ± 33.82 | 4.0 |

## Tarea 3: ablación progresiva de skips (c0=64)

### Eliminando de la más profunda a la más superficial

| Config. | c0 | skips | Parámetros | n semillas | IoU test (%) | Dice test (%) | Pixel acc (%) | t entreno medio (s) |
|---|---|---|---|---|---|---|---|---|
| 4 skips | 64 | 1111 | 31,043,521 | 5 | 91.94 ± 10.64 | 95.52 ± 6.24 | 98.89 ± 1.47 | 49.5 |
| 3 skips | 64 | 1110 | 28,684,225 | 5 | 93.53 ± 3.24 | 96.63 ± 1.75 | 99.11 ± 0.45 | 47.5 |
| 2 skips | 64 | 1100 | 28,094,401 | 5 | 96.16 ± 1.70 | 98.04 ± 0.89 | 99.47 ± 0.23 | 46.0 |
| 1 skips | 64 | 1000 | 27,946,945 | 5 | 93.02 ± 3.09 | 96.36 ± 1.65 | 99.02 ± 0.43 | 44.4 |
| 0 skips | 64 | 0000 | 27,910,081 | 5 | 79.90 ± 7.24 | 88.69 ± 4.47 | 96.70 ± 1.51 | 41.9 |

### Eliminando de la más superficial a la más profunda

| Config. | c0 | skips | Parámetros | n semillas | IoU test (%) | Dice test (%) | Pixel acc (%) | t entreno medio (s) |
|---|---|---|---|---|---|---|---|---|
| 4 skips | 64 | 1111 | 31,043,521 | 5 | 91.94 ± 10.64 | 95.52 ± 6.24 | 98.89 ± 1.47 | 49.5 |
| 3 skips | 64 | 0111 | 31,006,657 | 5 | 95.74 ± 1.20 | 97.82 ± 0.63 | 99.41 ± 0.16 | 46.5 |
| 2 skips | 64 | 0011 | 30,859,201 | 5 | 95.04 ± 1.91 | 97.45 ± 1.01 | 99.31 ± 0.26 | 45.1 |
| 1 skips | 64 | 0001 | 30,269,377 | 5 | 91.80 ± 3.43 | 95.70 ± 1.90 | 98.79 ± 0.59 | 43.6 |
| 0 skips | 64 | 0000 | 27,910,081 | 5 | 79.90 ± 7.24 | 88.69 ± 4.47 | 96.70 ± 1.51 | 41.9 |

Dispositivo(s): NVIDIA GeForce RTX 4050 Laptop GPU. Total de ejecuciones: 65.
