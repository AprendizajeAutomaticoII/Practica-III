# Práctica 3 · Aprendizaje Automático II · U-Net

Segmentación binaria de monedas con la U-Net de la presentación de clase
(*Presentación sobre la U-Net v03*, diapositivas 8-11) y el código base del notebook de clase
(`Ejemplo_AA2_U_Net_Mínimo_pub.ipynb`).

Tareas del enunciado:
1. Entrenar la U-Net y comprobar visualmente los resultados en test.
2. Simplificar la red reduciendo progresivamente el número de canales de cada etapa del encoder y del decoder.
3. Estudio de ablación eliminando progresivamente las conexiones *skip*.

## Estructura

```
Practica3_UNet.ipynb  notebook principal: código y resultados de las tres tareas (ya ejecutado)
datos/Monedas/        dataset de clase (4 imágenes de entrenamiento + 4 de test, 512x512)
src/dataset.py        DatasetMonedas (código del notebook de clase, rutas locales)
src/modelos.py        BloqueConv, BloqueEncoder, BloqueDecoder, UNet(c0, skips)
src/metricas.py       evaluar_segmentacion_binaria (pixel acc, IoU, Dice)
src/visualizacion.py  visualizar_segmentaciones_binarias (guarda PNG)
src/entrenar.py       bucle de entrenamiento del notebook de clase para UNA configuración
src/experimentos.py   lanza todo el plan (65 entrenamientos) y genera el resumen
src/comprobar.py      comprobaciones + estimación de tiempo antes de lanzar
src/repetir_con_figuras.py  repite con figura los dos casos raros
resultados/           salidas de los experimentos (ver resultados/LEEME.md)
```

## Cómo reproducir

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # con GPU NVIDIA
pip install -r requirements.txt
python src/comprobar.py               # comprueba entorno, dataset, modelo y estima el tiempo
python src/experimentos.py --prueba   # prueba de 1 época
python src/experimentos.py            # plan completo (reanudable)
```

Una sola configuración: `python src/entrenar.py --exp base --c0 64 --skips 1111 --semilla 42 --figura prueba.png`

## Plan experimental

Hiperparámetros del notebook de clase en todos los casos: BCEWithLogitsLoss, Adam (lr=1e-3,
weight_decay=1e-5), 50 épocas, batch_size=2, 512x512, umbral 0.5. Cada configuración
se repite con las semillas 42 (la del notebook), 43, 44, 45 y 46.

| Experimento | Configuraciones |
|---|---|
| base | c0=64, skips 1111 |
| canales | c0 = 32, 16, 8, 4, 2 (todas las etapas se dividen entre 2) |
| skips | 1110, 1100, 1000, 0000 (de la más profunda a la más superficial) y 0111, 0011, 0001 (al revés) |

`skips`: bit i = conexión del nivel i (nivel 1 = 512x512 … nivel 4 = 64x64).
