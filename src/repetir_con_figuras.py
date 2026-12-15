"""
Vuelve a entrenar los dos casos raros del plan, esta vez guardando su figura de segmentaciones
(en el plan solo se guardaron figuras de la semilla 42):

  - U-Net completa c0=64 semilla 45 -> IoU test 73,0 % (las otras semillas ~97 %)
  - Canales c0=8 semilla 44         -> IoU test 18,5 % (marca casi toda la imagen como moneda)

NO toca los resultados oficiales: escribe en resultados/4_casos_raros/ (que no entra en el
resumen) y las figuras en resultados/figuras/4_caso_raro_*.png. Compara el IoU nuevo con el
original (en la RTX 4050 salió idéntico).

Uso:  python src/repetir_con_figuras.py            (~2 min en la RTX 4050)
      python src/repetir_con_figuras.py --prueba   (1 época, para comprobar que funciona)
"""
import argparse
import json

from dataset import RAIZ
from entrenar import entrenar, carpeta_ejecucion

# (exp, c0, skips, semilla, nombre legible)
CASOS = [("base", 64, "1111", 45, "unet_completa_semilla_45"),
         ("canales", 8, "1111", 44, "canales_c0_08_semilla_44")]

p = argparse.ArgumentParser()
p.add_argument("--prueba", action="store_true")
a = p.parse_args()

dir_res = RAIZ / ("resultados_prueba" if a.prueba else "resultados")
dir_casos = dir_res / "4_casos_raros"
lineas = ["# Repetición de los casos raros con figura\n",
          "| Caso | IoU original (%) | IoU repetición (%) | Figura |", "|---|---|---|---|"]

for exp, c0, sk, s, nombre in CASOS:
    with open(carpeta_ejecucion(RAIZ / "resultados", exp, c0, sk, s) / "metricas.json", encoding="utf-8") as f:
        original = json.load(f)["iou"]
    figura = dir_res / "figuras" / f"4_caso_raro_{nombre}.png"
    nuevo = entrenar(exp, c0, sk, s, epochs=1 if a.prueba else 50,
                     carpeta=dir_casos / nombre, ruta_figura=figura)["iou"]
    lineas.append(f"| {nombre} | {original:.2f} | {nuevo:.2f} | `figuras/{figura.name}` |")

texto = "\n".join(lineas) + "\n"
(dir_casos / "comparacion.md").write_text(texto, encoding="utf-8")
print("\n" + texto)
