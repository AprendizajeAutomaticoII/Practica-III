"""
Entrena UNA U-Net con el bucle de entrenamiento del notebook de clase y guarda sus resultados.

Hiperparámetros del notebook de clase: BCEWithLogitsLoss, Adam(lr=1e-3, weight_decay=1e-5),
50 épocas, batch_size=2, imágenes 512x512, umbral 0.5.

Uso:
    python src/entrenar.py --exp base --c0 64 --skips 1111 --semilla 42
    python src/entrenar.py --exp canales --c0 16 --skips 1111 --semilla 42 --figura resultados/figuras/prueba.png

Salida en la carpeta de la ejecución (ver carpeta_ejecucion), p. ej.
resultados/2_reduccion_canales/c0_16/semilla_42/:
    metricas.json      métricas de test + parámetros, tiempos y VRAM
    historial.csv      loss, pixel acc e IoU de entrenamiento de cada época
    pred.npz           probabilidades del test en uint8 (0-255)                      [si hay figura]
    pesos.pth          state_dict (NO se sube a GitHub)                              [--guardar-pesos]
La figura del notebook de clase (original | máscara | probabilidad | predicción) se guarda en la
ruta indicada con --figura (en el plan: resultados/figuras/).
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import cargar_datasets, RAIZ
from modelos import UNet, contar_parametros
from metricas import evaluar_segmentacion_binaria
from visualizacion import visualizar_segmentaciones_binarias


# Nombres de carpeta legibles, uno por tarea del enunciado
CARPETA_TAREA = {"base": "1_unet_completa",
                 "canales": "2_reduccion_canales",
                 "skips": "3_ablacion_skips"}


def descripcion_skips(skips):
    """'1110' -> '1110_sin_nivel4', '1000' -> '1000_solo_nivel1', '0000' -> '0000_sin_skips'."""
    con = [str(i + 1) for i, b in enumerate(skips) if b == "1"]
    sin = [str(i + 1) for i, b in enumerate(skips) if b == "0"]
    if not sin:
        texto = "todas"
    elif not con:
        texto = "sin_skips"
    elif len(con) == 1:
        texto = f"solo_nivel{con[0]}"
    else:
        texto = ("sin_nivel" if len(sin) == 1 else "sin_niveles") + "y".join(sin)
    return f"{skips}_{texto}"


def subcarpeta_config(exp, c0, skips):
    if exp == "base":
        return Path(CARPETA_TAREA[exp])
    if exp == "canales":
        return Path(CARPETA_TAREA[exp]) / f"c0_{c0:02d}"
    return Path(CARPETA_TAREA[exp]) / descripcion_skips(skips)


def carpeta_ejecucion(dir_resultados, exp, c0, skips, semilla):
    return Path(dir_resultados) / subcarpeta_config(exp, c0, skips) / f"semilla_{semilla}"


def nombre_figura(exp, c0, skips):
    if exp == "base":
        return "1_unet_completa.png"
    if exp == "canales":
        return f"2_canales_c0_{c0:02d}.png"
    return f"3_skips_{descripcion_skips(skips)}.png"


def fijar_semilla(semilla):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sincronizar(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def entrenar(exp, c0, skips, semilla, epochs=50, lr=1e-3, batch_size=2,
             dir_resultados=None, carpeta=None, ruta_figura=None, guardar_pesos=False):
    if carpeta is None:
        dir_resultados = Path(dir_resultados) if dir_resultados else RAIZ / "resultados"
        carpeta = carpeta_ejecucion(dir_resultados, exp, c0, skips, semilla)
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)

    fijar_semilla(semilla)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n### {exp} | c0={c0} | skips={skips} | semilla={semilla} | dispositivo={device}")

    train_dataset, test_dataset = cargar_datasets()
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    modelo_unet = UNet(in_c=3, out_c=1, c0=c0, skips=skips).to(device)
    num_params = contar_parametros(modelo_unet)
    print(f"Parámetros entrenables totales: {num_params:,}")

    # BCEWithLogitsLoss = Sigmoid + Entropía Cruzada Binaria píxel a píxel
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(modelo_unet.parameters(), lr=lr, weight_decay=1e-5)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    historial = []
    sincronizar(device)
    t0 = time.time()

    for epoch in range(epochs):
        modelo_unet.train()
        perdida_total = 0.0
        interseccion = 0.0
        union = 0.0
        pixeles_correctos = 0
        pixeles_totales = 0

        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()

            # Propagación hacia adelante: logits [N, 1, 512, 512]
            logits = modelo_unet(images)
            loss = criterion(logits, masks)

            loss.backward()
            optimizer.step()

            perdida_total += loss.item()

            # Métricas rápidas de seguimiento en entrenamiento
            with torch.no_grad():
                preds = (torch.sigmoid(logits) >= 0.5).to(torch.float32)
                pixeles_correctos += (preds == masks).sum().item()
                pixeles_totales += masks.numel()

                interseccion += ((preds == 1.0) & (masks == 1.0)).sum().item()
                union += ((preds == 1.0) | (masks == 1.0)).sum().item()

        perdida_media = perdida_total / len(train_loader)
        pixel_acc = 100.0 * pixeles_correctos / pixeles_totales
        iou_moneda = 100.0 * interseccion / (union + 1e-8)
        historial.append({"epoca": epoch + 1, "loss": perdida_media,
                          "pixel_acc": pixel_acc, "iou": iou_moneda})

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:02d}/{epochs} | Loss (BCE): {perdida_media:.4f} | "
                  f"Pixel Acc: {pixel_acc:.2f}% | IoU Moneda: {iou_moneda:.2f}%")

    sincronizar(device)
    t_entreno = time.time() - t0
    vram_pico = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.0

    # Evaluación en test (función del notebook de clase)
    metricas = evaluar_segmentacion_binaria(modelo_unet, test_loader, device)

    # Tiempo de inferencia por imagen (media sobre el test)
    modelo_unet.eval()
    with torch.no_grad():
        sincronizar(device)
        t1 = time.time()
        for imagen, _ in test_dataset:
            modelo_unet(imagen.unsqueeze(0).to(device))
        sincronizar(device)
    t_inferencia_ms = 1000.0 * (time.time() - t1) / len(test_dataset)

    # --- Guardado ---
    with open(carpeta / "historial.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["epoca", "loss", "pixel_acc", "iou"])
        w.writeheader()
        w.writerows(historial)

    if ruta_figura:
        Path(ruta_figura).parent.mkdir(parents=True, exist_ok=True)
        visualizar_segmentaciones_binarias(
            modelo_unet, test_dataset, device, ruta_figura,
            titulo=f"U-Net c0={c0}, skips={skips} (semilla {semilla}) - IoU test {metricas['iou']:.2f}%")
        probs = []
        with torch.no_grad():
            for imagen, _ in test_dataset:
                p = torch.sigmoid(modelo_unet(imagen.unsqueeze(0).to(device))).squeeze().cpu().numpy()
                probs.append(np.round(p * 255).astype(np.uint8))
        np.savez_compressed(carpeta / "pred.npz", prob=np.stack(probs),
                            nombres=np.array(test_dataset.archivos))

    if guardar_pesos:
        # Para recargarlos: modelo.load_state_dict(torch.load(ruta, map_location=device, weights_only=True))
        torch.save(modelo_unet.state_dict(), carpeta / "pesos.pth")

    resultado = {
        "exp": exp, "c0": c0, "skips": skips, "semilla": semilla, "epochs": epochs,
        "params": num_params, **metricas,
        "loss_final": historial[-1]["loss"], "iou_train_final": historial[-1]["iou"],
        "t_entreno_s": round(t_entreno, 2), "vram_pico_MB": round(vram_pico, 1),
        "t_inferencia_ms": round(t_inferencia_ms, 2),
        "dispositivo": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
    }
    # metricas.json se escribe el último: si existe, la ejecución terminó bien
    with open(carpeta / "metricas.json", "w", encoding="utf-8") as f:
        json.dump(resultado, f, indent=2, ensure_ascii=False)

    print(f"Tiempo de entrenamiento: {t_entreno:.1f} s | VRAM pico: {vram_pico:.0f} MB | "
          f"Inferencia: {t_inferencia_ms:.1f} ms/img -> {carpeta.relative_to(RAIZ) if carpeta.is_relative_to(RAIZ) else carpeta}")

    del modelo_unet, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return resultado


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Entrena una U-Net (Práctica 3 AA2)")
    p.add_argument("--exp", default="base")
    p.add_argument("--c0", type=int, default=64)
    p.add_argument("--skips", default="1111", help="4 bits, nivel 1 (512x512) ... nivel 4 (64x64)")
    p.add_argument("--semilla", type=int, default=42)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--figura", default=None, help="ruta del PNG de segmentaciones (opcional)")
    p.add_argument("--guardar-pesos", action="store_true")
    a = p.parse_args()
    entrenar(a.exp, a.c0, a.skips, a.semilla, epochs=a.epochs,
             ruta_figura=a.figura, guardar_pesos=a.guardar_pesos)
