"""
Comprobaciones antes de lanzar los experimentos (tarda poco, ejecútalo primero):
  1. PyTorch y GPU (CUDA).
  2. Que el dataset se carga: 4 imágenes de entrenamiento y 4 de test, 512x512.
  3. Que la U-Net de cada configuración del plan da salida [N,1,H,W] y que la completa
     tiene 31.043.521 parámetros (cuenta hecha a mano con el diagrama del profesor).
  4. Mini benchmark en GPU para estimar cuánto tardará el plan completo.
Guarda además la arquitectura impresa (print(modelo), como en el notebook) en
resultados/resumen/arquitectura_unet.txt para la memoria.
"""
import sys
import time

import torch
import torch.nn as nn

from dataset import cargar_datasets, RAIZ
from modelos import UNet, contar_parametros
from experimentos import PLAN, SEMILLAS

PARAMS_ESPERADOS = 31_043_521
ok = True

print("=== 1. Entorno ===")
print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__}")
cuda = torch.cuda.is_available()
if cuda:
    prop = torch.cuda.get_device_properties(0)
    print(f"GPU: {prop.name} | VRAM: {prop.total_memory / 2**30:.1f} GB | CUDA {torch.version.cuda}")
else:
    print("AVISO: no hay CUDA. Los experimentos irían en CPU (muy lento). "
          "Revisa que PyTorch esté instalado con soporte CUDA.")
    ok = False

print("\n=== 2. Dataset ===")
train_ds, test_ds = cargar_datasets()
img, msk = train_ds[0]
print(f"Entrenamiento: {len(train_ds)} {train_ds.archivos} | Test: {len(test_ds)} {test_ds.archivos}")
print(f"Imagen {tuple(img.shape)} | Máscara {tuple(msk.shape)} valores {torch.unique(msk).tolist()}")
if len(train_ds) != 4 or len(test_ds) != 4 or tuple(img.shape) != (3, 512, 512):
    print("ERROR: el dataset no es el esperado")
    ok = False

print("\n=== 3. Modelos (CPU, entrada 1x3x64x64) ===")
x = torch.randn(1, 3, 64, 64)
for exp, c0, sk in PLAN:
    m = UNet(c0=c0, skips=sk).eval()
    with torch.no_grad():
        y = m(x)
    bien = tuple(y.shape) == (1, 1, 64, 64)
    ok &= bien
    print(f"{exp:8s} c0={c0:3d} skips={sk}: salida {tuple(y.shape)} | {contar_parametros(m):>11,} parámetros {'OK' if bien else 'ERROR'}")
completa = UNet(c0=64)
n = contar_parametros(completa)
print(f"U-Net completa: {n:,} parámetros (esperado {PARAMS_ESPERADOS:,}) -> {'OK' if n == PARAMS_ESPERADOS else 'ERROR'}")
ok &= n == PARAMS_ESPERADOS
(RAIZ / "resultados" / "resumen").mkdir(parents=True, exist_ok=True)
with open(RAIZ / "resultados" / "resumen" / "arquitectura_unet.txt", "w", encoding="utf-8") as f:
    f.write(str(completa) + f"\n\nParámetros entrenables totales: {n:,}\n")

if cuda:
    print("\n=== 4. Benchmark en GPU (batch 2, 512x512, 2 pasos de calentamiento + 5 medidos) ===")
    dev = torch.device("cuda")
    xb = torch.randn(2, 3, 512, 512, device=dev)
    yb = (torch.rand(2, 1, 512, 512, device=dev) > 0.5).float()
    total = 0.0
    for exp, c0, sk in [("base", 64, "1111")] + PLAN[1:]:
        m = UNet(c0=c0, skips=sk).to(dev)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        crit = nn.BCEWithLogitsLoss()
        torch.cuda.reset_peak_memory_stats()
        for i in range(7):
            if i == 2:
                torch.cuda.synchronize()
                t0 = time.time()
            opt.zero_grad()
            crit(m(xb), yb).backward()
            opt.step()
        torch.cuda.synchronize()
        t_paso = (time.time() - t0) / 5
        t_run = t_paso * 100 + 3   # 50 épocas x 2 pasos + carga de datos/evaluación (aprox.)
        total += t_run * len(SEMILLAS)
        print(f"{exp:8s} c0={c0:3d} skips={sk}: {t_paso*1000:7.1f} ms/paso | ~{t_run:5.0f} s por entrenamiento | "
              f"VRAM pico {torch.cuda.max_memory_allocated()/2**20:6.0f} MB")
        del m, opt
        torch.cuda.empty_cache()
    print(f"\nEstimación del plan completo ({len(PLAN)} configs x {len(SEMILLAS)} semillas): ~{total/60:.0f} min")

print("\n" + ("TODO OK: se puede lanzar  python src/experimentos.py" if ok else "HAY PROBLEMAS: revisa lo de arriba antes de lanzar"))
sys.exit(0 if ok else 1)
