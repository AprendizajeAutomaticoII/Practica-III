"""
U-Net de la presentación del profesor ("Presentación sobre la U-Net v03", diapositivas 8-11),
con los nombres de clase del notebook Ejemplo_AA2_U_Net_Mínimo_pub.ipynb.

Leyenda del diagrama (diapositiva 8):
  - flecha azul    : Convolucional 3x3, stride 1, padding 1 + BatchNorm + ReLU
  - flecha roja    : Max pool (2x2)
  - flecha amarilla: Convolucional transpuesta 2x2, stride 2, padding 0
  - flecha verde   : Copiar y concatenar (skip connection)
  - flecha morada  : Convolucional 1x1, stride 1, padding 0

Añadidos nuestros (no están en el material del profesor), para las tareas del enunciado:
  - c0    (añadido para la reducción de canales): canales del primer nivel (64 en el
            diagrama). Los niveles siguientes usan c0*2, c0*4, c0*8 y el cuello c0*16.
  - skips (añadido para el estudio de ablación de skips): texto tipo "1110". El carácter i
            es la conexión del nivel i (nivel 1 = 512x512 ... nivel 4 = 64x64). Si una
            conexión se quita, el decoder de ese nivel no concatena nada y su BloqueConv
            recibe la mitad de canales.
Con c0=64 y skips="1111" es exactamente la red del diagrama.
"""
import torch
import torch.nn as nn


class BloqueConv(nn.Module):
    """
    Bloque convolucional elemental (dos flechas azules del diagrama):
    Aplica dos convoluciones 3x3 (stride=1, padding=1), cada una seguida de
    BatchNorm2d y ReLU. Conserva intactas las dimensiones espaciales (H, W).
    """
    def __init__(self, in_c, out_c):
        super().__init__()
        self.bloque = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.bloque(x)


class BloqueEncoder(nn.Module):
    """
    Bloque codificador (rama contractiva):
    Extrae características con un BloqueConv y divide H y W a la mitad con MaxPool2d (2x2).
    Devuelve la tupla (skip, pooled).
    """
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = BloqueConv(in_c, out_c)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        skip = self.conv(x)        # rectángulo gris del diagrama (lo que viaja por la flecha verde)
        pooled = self.pool(skip)   # flecha roja
        return skip, pooled


class BloqueDecoder(nn.Module):
    """
    Bloque decodificador (rama expansiva):
    Duplica H y W mediante ConvTranspose2d (2x2, stride=2, padding=0), concatena
    la conexión skip por el eje de canales (dim=1) y refina con un BloqueConv.
    """
    def __init__(self, in_c, out_c, usar_skip=True):
        super().__init__()
        self.usar_skip = usar_skip   # añadido para el estudio de ablación de skips
        self.up = nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2, padding=0)
        canales_conv = out_c * 2 if usar_skip else out_c
        self.conv = BloqueConv(canales_conv, out_c)

    def forward(self, x, skip):
        x = self.up(x)                         # flecha amarilla
        if self.usar_skip:                     # añadido para el estudio de ablación de skips
            x = torch.cat([skip, x], dim=1)    # flecha verde + símbolo (+): copiar y concatenar
        return self.conv(x)


def _normalizar_skips(skips):
    if isinstance(skips, str):
        skips = [c == "1" for c in skips]
    skips = tuple(bool(s) for s in skips)
    assert len(skips) == 4, "skips debe tener 4 valores (niveles 1 a 4)"
    return skips


class UNet(nn.Module):
    """
    U-Net de 4 niveles para segmentación binaria:
      Entrada: [N, 3, 512, 512]
      Salida : [N, 1, 512, 512] (logits píxel a píxel)
    """
    # c0: añadido para la reducción de canales. Con c0=64 es la red original.
    # skips: añadido para el estudio de ablación de skips. "1111" = todas.
    def __init__(self, in_c=3, out_c=1, c0=64, skips="1111"):
        super().__init__()
        self.skips = _normalizar_skips(skips)
        c1, c2, c3, c4, c5 = c0, c0 * 2, c0 * 4, c0 * 8, c0 * 16   # 64,128,256,512,1024 en el diagrama

        # Rama contractiva (encoder)
        self.enc1 = BloqueEncoder(in_c, c1)   # 512x512
        self.enc2 = BloqueEncoder(c1, c2)     # 256x256
        self.enc3 = BloqueEncoder(c2, c3)     # 128x128
        self.enc4 = BloqueEncoder(c3, c4)     # 64x64

        # Cuello de botella (32x32)
        self.cuello = BloqueConv(c4, c5)

        # Rama expansiva (decoder)
        self.dec4 = BloqueDecoder(c5, c4, usar_skip=self.skips[3])   # 64x64
        self.dec3 = BloqueDecoder(c4, c3, usar_skip=self.skips[2])   # 128x128
        self.dec2 = BloqueDecoder(c3, c2, usar_skip=self.skips[1])   # 256x256
        self.dec1 = BloqueDecoder(c2, c1, usar_skip=self.skips[0])   # 512x512

        # Convolución 1x1 final (flecha morada): c0 -> 1 canal de logits
        self.salida = nn.Conv2d(c1, out_c, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        s1, x = self.enc1(x)
        s2, x = self.enc2(x)
        s3, x = self.enc3(x)
        s4, x = self.enc4(x)

        x = self.cuello(x)

        x = self.dec4(x, s4)
        x = self.dec3(x, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)

        return self.salida(x)


def contar_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)
