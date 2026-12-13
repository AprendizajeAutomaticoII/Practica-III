"""
Dataset de monedas (código del notebook del profesor: Ejemplo_AA2_U_Net_Mínimo_pub.ipynb).

Único cambio respecto al original: las rutas son locales (carpeta datos/ del repo)
en lugar de Google Drive, y solo se leen ficheros .png (como dice su docstring).
"""
from pathlib import Path
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

RAIZ = Path(__file__).resolve().parent.parent
DIR_DATOS = RAIZ / "datos" / "Monedas"

DIR_IMAGENES_ENTRENAMIENTO = DIR_DATOS / "imagenes_entrenamiento"
DIR_MASCARAS_ENTRENAMIENTO = DIR_DATOS / "etiquetas_entrenamiento"
DIR_IMAGENES_TEST = DIR_DATOS / "imagenes_test"
DIR_MASCARAS_TEST = DIR_DATOS / "etiquetas_test"

TAMANO_IMG = (512, 512)


class DatasetMonedas(Dataset):
    """
    Carga pares (imagen RGB, máscara binaria) exclusivamente en formato PNG
    con coincidencia exacta de nombre entre ambas carpetas.
    """
    def __init__(self, dir_imagenes, dir_mascaras, tamano=(512, 512)):
        self.dir_imagenes = Path(dir_imagenes)
        self.dir_mascaras = Path(dir_mascaras)
        self.archivos = []

        for ruta_img in sorted(self.dir_imagenes.iterdir()):
            if ruta_img.suffix.lower() == ".png" and (self.dir_mascaras / ruta_img.name).exists():
                self.archivos.append(ruta_img.name)

        self.transform_imagen = v2.Compose([
            v2.Resize(tamano, interpolation=v2.InterpolationMode.BILINEAR),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True)
        ])

        self.transform_mascara = v2.Compose([
            v2.Resize(tamano, interpolation=v2.InterpolationMode.NEAREST),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True)
        ])

    def __len__(self):
        return len(self.archivos)

    def __getitem__(self, idx):
        nombre = self.archivos[idx]

        imagen = Image.open(self.dir_imagenes / nombre).convert("RGB")
        mascara = Image.open(self.dir_mascaras / nombre).convert("L")

        imagen = self.transform_imagen(imagen)             # [3, 512, 512] en [0.0, 1.0]
        mascara = self.transform_mascara(mascara)          # [1, 512, 512] en [0.0, 1.0]

        # Binarización estricta: 0.0 -> Fondo (negro) | 1.0 -> Moneda (blanco)
        mascara = (mascara > 0.5).to(torch.float32)

        return imagen, mascara


def cargar_datasets(tamano=TAMANO_IMG):
    train_dataset = DatasetMonedas(DIR_IMAGENES_ENTRENAMIENTO, DIR_MASCARAS_ENTRENAMIENTO, tamano=tamano)
    test_dataset = DatasetMonedas(DIR_IMAGENES_TEST, DIR_MASCARAS_TEST, tamano=tamano)
    return train_dataset, test_dataset
