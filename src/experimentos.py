"""
Lanza TODOS los experimentos de la práctica, uno detrás de otro, y genera el resumen.

Tareas del enunciado:
  1. base    : U-Net completa del profesor (c0=64, las 4 skips).
  2. canales : reducir progresivamente el número de canales de TODAS las etapas
               (encoder y decoder), dividiendo entre 2: c0 = 64 -> 32 -> 16 -> 8 -> 4 -> 2.
  3. skips   : ablación eliminando progresivamente las conexiones skip (red completa),
               en los dos sentidos:
                 de la más profunda a la más superficial: 1111 -> 1110 -> 1100 -> 1000 -> 0000
                 de la más superficial a la más profunda: 1111 -> 0111 -> 0011 -> 0001 -> 0000
               (bit i = skip del nivel i; nivel 1 = 512x512, nivel 4 = 64x64)

Cada configuración se repite con 5 semillas (con 4 imágenes de test una sola ejecución
no es fiable). La semilla 42 es la del notebook del profesor. Orden: primero TODAS las
configuraciones con la semilla 42, luego con la 43, etc. Así, si se corta, ya hay una
pasada completa.

Estructura de resultados/ (ver resultados/LEEME.md):
  resumen/                     resumen.csv y tabla_resumen.md
  figuras/                     figura de segmentaciones de cada configuración (semilla 42)
  1_unet_completa/semilla_XX/
  2_reduccion_canales/c0_XX/semilla_XX/
  3_ablacion_skips/<skips>_<descripción>/semilla_XX/

Es reanudable: si una ejecución ya tiene metricas.json, se salta. Si algo falla
(p. ej. falta memoria), se anota en resultados/errores.log y se sigue con la siguiente.

Uso:
    python src/experimentos.py --listar        # ver el plan
    python src/experimentos.py --prueba        # prueba rápida (1 época, semilla 42) en resultados_prueba/
    python src/experimentos.py                 # TODO el plan (deja el portátil enchufado)
    python src/experimentos.py --solo base     # solo un experimento
    python src/experimentos.py --resumen       # solo regenerar resumen/resumen.csv y resumen/tabla_resumen.md
"""
import argparse
import csv
import json
import statistics
import time
import traceback
from pathlib import Path

from dataset import RAIZ
from entrenar import entrenar, carpeta_ejecucion, nombre_figura, CARPETA_TAREA

SEMILLAS = [42, 43, 44, 45, 46]

PLAN = (
    [("base", 64, "1111")]
    + [("canales", c0, "1111") for c0 in (32, 16, 8, 4, 2)]
    + [("skips", 64, s) for s in ("1110", "1100", "1000", "0000",    # profunda -> superficial
                                  "0111", "0011", "0001")]           # superficial -> profunda
)

SECUENCIAS_SKIPS = {
    "de la más profunda a la más superficial": ["1111", "1110", "1100", "1000", "0000"],
    "de la más superficial a la más profunda": ["1111", "0111", "0011", "0001", "0000"],
}


def leer_resultados(dir_res):
    """Lee las métricas de las tres tareas (no incluye 4_casos_raros)."""
    filas = []
    for f in sorted(f for t in CARPETA_TAREA.values() for f in (Path(dir_res) / t).rglob("metricas.json")):
        with open(f, encoding="utf-8") as fh:
            filas.append(json.load(fh))
    return filas


def _media_std(vals):
    if len(vals) == 1:
        return f"{vals[0]:.2f}"
    return f"{statistics.mean(vals):.2f} ± {statistics.stdev(vals):.2f}"


def generar_resumen(dir_res):
    dir_res = Path(dir_res)
    filas = leer_resultados(dir_res)
    if not filas:
        print("No hay resultados todavía.")
        return
    dir_resumen = dir_res / "resumen"
    dir_resumen.mkdir(parents=True, exist_ok=True)

    columnas = ["exp", "c0", "skips", "semilla", "epochs", "params", "iou", "dice", "pixel_acc",
                "tp", "fp", "fn", "loss_final", "iou_train_final", "t_entreno_s", "vram_pico_MB",
                "t_inferencia_ms", "dispositivo", "torch"]
    with open(dir_resumen / "resumen.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columnas, extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)

    # Agrupar por configuración (c0, skips); la config base sirve para las tres tareas
    grupos = {}
    for r in filas:
        grupos.setdefault((r["c0"], r["skips"]), []).append(r)

    def fila_md(c0, skips, etiqueta):
        rs = grupos.get((c0, skips))
        if not rs:
            return f"| {etiqueta} | {c0} | {skips} | - | 0 | (pendiente) | | | | | |\n"
        iou = [r['iou'] for r in rs]
        return (f"| {etiqueta} | {c0} | {skips} | {rs[0]['params']:,} | {len(rs)} | "
                f"{_media_std(iou)} | {statistics.median(iou):.2f} | {min(iou):.2f} – {max(iou):.2f} | "
                f"{_media_std([r['dice'] for r in rs])} | "
                f"{statistics.median([r['iou_train_final'] for r in rs]):.2f} | "
                f"{statistics.mean([r['t_entreno_s'] for r in rs]):.1f} |\n")

    cab = ("| Config. | c0 | skips | Parámetros | n semillas | IoU test (%) | IoU test mediana | "
           "IoU test mín – máx | Dice test (%) | IoU entreno mediana | t entreno medio (s) |\n"
           "|---|---|---|---|---|---|---|---|---|---|---|\n")
    md = ("# Resumen de resultados\n\nIoU y Dice en test: media ± desviación típica entre las 5 semillas, "
          "más mediana y rango. IoU entreno: el del final del entrenamiento.\n\n")
    md += "## Tarea 1: U-Net completa\n\n" + cab + fila_md(64, "1111", "base")
    md += "\n## Tarea 2: reducción progresiva de canales\n\n" + cab
    for c0 in (64, 32, 16, 8, 4, 2):
        md += fila_md(c0, "1111", f"c0={c0}")
    md += "\n## Tarea 3: ablación progresiva de skips (c0=64)\n"
    for titulo, seq in SECUENCIAS_SKIPS.items():
        md += f"\n### Eliminando {titulo}\n\n" + cab
        for s in seq:
            md += fila_md(64, s, f"{s.count('1')} skips")
    disp = sorted({r["dispositivo"] for r in filas})
    md += f"\nDispositivo(s): {', '.join(disp)}. Total de ejecuciones: {len(filas)}.\n"

    with open(dir_resumen / "tabla_resumen.md", "w", encoding="utf-8") as f:
        f.write(md)
    print(f"\nResumen actualizado en {dir_resumen.relative_to(RAIZ)}/")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--listar", action="store_true")
    p.add_argument("--prueba", action="store_true", help="1 época, solo semilla 42, en resultados_prueba/")
    p.add_argument("--solo", choices=["base", "canales", "skips"])
    p.add_argument("--resumen", action="store_true")
    p.add_argument("--epochs", type=int, default=50)
    a = p.parse_args()

    dir_res = RAIZ / ("resultados_prueba" if a.prueba else "resultados")
    epochs = 1 if a.prueba else a.epochs
    semillas = SEMILLAS[:1] if a.prueba else SEMILLAS
    plan = [c for c in PLAN if a.solo is None or c[0] == a.solo]
    tareas = [(exp, c0, sk, s) for s in semillas for (exp, c0, sk) in plan]

    if a.resumen:
        generar_resumen(dir_res)
        return
    if a.listar:
        for i, t in enumerate(tareas, 1):
            hecho = (carpeta_ejecucion(dir_res, *t) / "metricas.json").exists()
            print(f"{i:3d}. exp={t[0]:8s} c0={t[1]:3d} skips={t[2]} semilla={t[3]}  {'[hecho]' if hecho else ''}")
        print(f"Total: {len(tareas)} entrenamientos de {epochs} épocas")
        return

    dir_res.mkdir(parents=True, exist_ok=True)
    t_inicio = time.time()
    hechas = 0
    for i, (exp, c0, sk, s) in enumerate(tareas, 1):
        carpeta = carpeta_ejecucion(dir_res, exp, c0, sk, s)
        if (carpeta / "metricas.json").exists():
            print(f"[{i}/{len(tareas)}] ya hecho: {carpeta.relative_to(RAIZ)}")
            continue
        print(f"\n[{i}/{len(tareas)}] ======================================================")
        try:
            primera = (s == SEMILLAS[0])
            entrenar(exp, c0, sk, s, epochs=epochs, carpeta=carpeta,
                     ruta_figura=dir_res / "figuras" / nombre_figura(exp, c0, sk) if primera else None,
                     guardar_pesos=primera and not a.prueba)
            hechas += 1
        except Exception:
            print(f"!!! ERROR en {exp} c0={c0} skips={sk} semilla={s} (sigo con la siguiente)")
            with open(dir_res / "errores.log", "a", encoding="utf-8") as f:
                f.write(f"\n=== {time.ctime()} | {exp} c0={c0} skips={sk} semilla={s}\n")
                f.write(traceback.format_exc())
            traceback.print_exc()
        transcurrido = time.time() - t_inicio
        if hechas:
            restantes = len(tareas) - i
            print(f"--- Llevo {transcurrido/60:.1f} min. Quedan {restantes} entrenamientos "
                  f"(~{transcurrido/hechas*restantes/60:.0f} min estimados, a ojo)")
        generar_resumen(dir_res)   # se actualiza tras cada ejecución

    print(f"\nFIN. Tiempo total: {(time.time()-t_inicio)/60:.1f} min")


if __name__ == "__main__":
    main()
