"""
Evaluación en test (función evaluar_segmentacion_binaria del notebook del profesor).
Único cambio: además de imprimir, devuelve las métricas en un diccionario para guardarlas.

  Exactitud = PÍXELES CORRECTOS / PÍXELES TOTALES
  IoU  = TP / (TP + FP + FN)
  Dice = 2*TP / (2*TP + FP + FN) = 2*IoU / (1 + IoU)
"""
import torch


def evaluar_segmentacion_binaria(modelo, dataloader, device, umbral=0.5, imprimir=True):
    modelo.eval()

    tp = 0.0  # Verdaderos positivos (Moneda predicha como Moneda)
    fp = 0.0  # Falsos positivos     (Fondo predicho como Moneda)
    fn = 0.0  # Falsos negativos     (Moneda predicha como Fondo)
    pixeles_correctos = 0
    pixeles_totales = 0

    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device)

            preds = (torch.sigmoid(modelo(images)) >= umbral).to(torch.float32)

            pixeles_correctos += (preds == masks).sum().item()
            pixeles_totales += masks.numel()

            tp += ((preds == 1.0) & (masks == 1.0)).sum().item()
            fp += ((preds == 1.0) & (masks == 0.0)).sum().item()
            fn += ((preds == 0.0) & (masks == 1.0)).sum().item()

    pixel_acc = 100.0 * pixeles_correctos / pixeles_totales
    iou = 100.0 * tp / (tp + fp + fn + 1e-8)
    dice = 100.0 * (2.0 * tp) / (2.0 * tp + fp + fn + 1e-8)

    if imprimir:
        print("=== Evaluación Binaria en el Conjunto de Test ===")
        print(f"Exactitud Pixel    : {pixel_acc:.2f}%")
        print(f"IoU (Jaccard)      : {iou:.2f}%")
        print(f"Dice Score (F1)    : {dice:.2f}%")

    return {"pixel_acc": pixel_acc, "iou": iou, "dice": dice,
            "tp": int(tp), "fp": int(fp), "fn": int(fn)}
