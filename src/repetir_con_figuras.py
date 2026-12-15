"""
Vuelve a entrenar los dos casos raros del plan, esta vez guardando su figura de segmentaciones
(en el plan solo se guardaron figuras de la semilla 42):

  - base    c0=64 skips=1111 semilla 45 -> IoU test 73,0 % (las otras semillas ~97 %)
  - canales c0=8  skips=1111 semilla 44 -> IoU test 18,5 % (marca casi toda la imagen como moneda)

NO toca los resultados oficiales: escribe en resultados/repeticiones_con_figura/, a un nivel
más de profundidad, así que no entra en resumen.csv. Con cuDNN la repetición puede no ser
idéntica bit a bit: el script compara el IoU nuevo con el original.

Uso:  python src/repetir_con_figuras.py            (~2 min en la RTX 4050)
      python src/repetir_con_figuras.py --prueba   (1 época, para comprobar que funciona)
"""
import argparse
import json

from dataset import RAIZ
from entrenar import entrenar, nombre_ejecucion

CASOS = [("base", 64, "1111", 45), ("canales", 8, "1111", 44)]

p = argparse.ArgumentParser()
p.add_argument("--prueba", action="store_true")
a = p.parse_args()

dir_salida = RAIZ / ("resultados_prueba" if a.prueba else "resultados") / "repeticiones_con_figura"
lineas = ["# Repetición de los casos raros con figura\n",
          "| Caso | IoU original (%) | IoU repetición (%) | Figura |", "|---|---|---|---|"]

for exp, c0, sk, s in CASOS:
    nombre = nombre_ejecucion(c0, sk, s)
    with open(RAIZ / "resultados" / exp / nombre / "metricas.json", encoding="utf-8") as f:
        original = json.load(f)["iou"]
    nuevo = entrenar(exp, c0, sk, s, epochs=1 if a.prueba else 50,
                     dir_resultados=dir_salida, guardar_figuras=True)["iou"]
    lineas.append(f"| {exp} c0={c0} skips={sk} semilla {s} | {original:.2f} | {nuevo:.2f} | "
                  f"`{exp}/{nombre}/segmentaciones.png` |")

texto = "\n".join(lineas) + "\n"
(dir_salida / "comparacion.md").write_text(texto, encoding="utf-8")
print("\n" + texto)
print("Si el IoU de la repetición se parece al original (o falla de la misma forma), la figura "
      "sirve para explicar el caso en la memoria.")
