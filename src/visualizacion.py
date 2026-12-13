"""
Visualización de segmentaciones (función del notebook del profesor).
Único cambio: guarda la figura en un PNG en vez de plt.show(), para poder
dejar los entrenamientos corriendo sin pantalla.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


def visualizar_segmentaciones_binarias(modelo, dataset, device, ruta_salida,
                                       num_imagenes=4, umbral=0.5, titulo=None):
    modelo.eval()
    n = min(num_imagenes, len(dataset))

    fig, axes = plt.subplots(n, 4, figsize=(14, 3.5 * n), squeeze=False)

    with torch.no_grad():
        for i in range(n):
            imagen, mascara = dataset[i]

            # Añadimos dimensión de batch [1, 3, 512, 512], predecimos y la quitamos
            logits = modelo(imagen.unsqueeze(0).to(device))
            prob = torch.sigmoid(logits).squeeze(0).cpu()
            pred = (prob >= umbral).to(torch.float32)

            axes[i, 0].imshow(imagen.permute(1, 2, 0).clamp(0, 1))
            axes[i, 0].set_title(f"Original ({dataset.archivos[i]})")
            axes[i, 0].axis('off')

            axes[i, 1].imshow(mascara.squeeze(0), cmap='gray', vmin=0.0, vmax=1.0)
            axes[i, 1].set_title("Máscara Real")
            axes[i, 1].axis('off')

            axes[i, 2].imshow(prob.squeeze(0), cmap='magma', vmin=0.0, vmax=1.0)
            axes[i, 2].set_title("Probabilidad P(Moneda)")
            axes[i, 2].axis('off')

            axes[i, 3].imshow(pred.squeeze(0), cmap='gray', vmin=0.0, vmax=1.0)
            axes[i, 3].set_title(f"Predicción (p ≥ {umbral})")
            axes[i, 3].axis('off')

    plt.suptitle(titulo or "Segmentación Binaria de Monedas con U-Net", fontsize=14)
    plt.tight_layout()
    plt.savefig(ruta_salida, dpi=100)
    plt.close(fig)
