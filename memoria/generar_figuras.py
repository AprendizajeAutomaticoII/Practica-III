"""Generate the report figures that are not already in resultados/figuras/, and the result tables.

Everything is read from resultados/; nothing is trained.

Usage: python memoria/generar_figuras.py
"""
import csv
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "datos" / "Monedas"
RESULTS = ROOT / "resultados"
OUT = ROOT / "memoria" / "figuras"
TABLES = ROOT / "memoria" / "tablas"

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#6b6b6b"
CHANNELS = [64, 32, 16, 8, 4, 2]
DEEP_FIRST = ["1111", "1110", "1100", "1000", "0000"]
SHALLOW_FIRST = ["1111", "0111", "0011", "0001", "0000"]
BASE_DIR = RESULTS / "1_unet_completa"
CHANNELS_DIR = RESULTS / "2_reduccion_canales"
SKIPS_DIR = RESULTS / "3_ablacion_skips"
RARE_DIR = RESULTS / "4_casos_raros"

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bdbdbd", "axes.grid": True, "axes.axisbelow": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "font.size": 9,
                     "axes.titlesize": 10})

with open(RESULTS / "resumen" / "resumen.csv", encoding="utf-8") as f:
    ROWS = list(csv.DictReader(f))


def runs(c0: int, skips: str) -> list[dict[str, str]]:
    """The 5 runs (one per seed) of a configuration."""
    found = [r for r in ROWS if int(r["c0"]) == c0 and r["skips"] == skips]
    assert len(found) == 5, (c0, skips)
    return sorted(found, key=lambda r: int(r["semilla"]))


def column(rows: list[dict[str, str]], key: str) -> list[float]:
    return [float(r[key]) for r in rows]


def history(folder: Path) -> dict[str, list[float]]:
    with open(folder / "historial.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: column(rows, k) for k in ("epoca", "loss", "iou")}


def test_image(name: str) -> np.ndarray:
    return np.asarray(Image.open(DATA / "imagenes_test" / name).convert("RGB"))


def test_mask(name: str) -> np.ndarray:
    return np.asarray(Image.open(DATA / "etiquetas_test" / name).convert("L")) > 127


def probability(folder: Path, name: str) -> np.ndarray:
    """Saved test probabilities (uint8, 0-255) of one image."""
    data = np.load(folder / "pred.npz")
    return data["prob"][list(data["nombres"]).index(name)]


def frame(ax: plt.Axes) -> None:
    """Image axes: no ticks, thin border so that an all-white mask is still visible."""
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for side in ax.spines.values():
        side.set(visible=True, color="#9e9e9e", linewidth=0.8)


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


def dataset_example(name: str = "money_001.png") -> None:
    """Training image next to its binary mask."""
    image = Image.open(DATA / "imagenes_entrenamiento" / name).convert("RGB")
    mask = Image.open(DATA / "etiquetas_entrenamiento" / name).convert("L")

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.3))
    axes[0].imshow(image)
    axes[0].set_title("Imagen", fontsize=10)
    axes[1].imshow(mask, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Máscara", fontsize=10)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "ejemplo_dataset.png", dpi=200)
    plt.close(fig)


def seed_curves() -> None:
    """Training loss and IoU of the 5 seeds of the full network."""
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6))
    for seed in (42, 43, 44, 46, 45):
        h = history(BASE_DIR / f"semilla_{seed}")
        style = dict(color=ORANGE, lw=2) if seed == 45 else dict(color=BLUE, lw=1.2, alpha=0.6)
        label = {45: "semilla 45", 42: "otras semillas"}.get(seed)
        axes[0].plot(h["epoca"], h["loss"], **style)
        axes[1].plot(h["epoca"], h["iou"], label=label, **style)
    axes[0].set(title="Pérdida (BCE)", xlabel="Época", ylim=(0, None))
    axes[1].set(title="IoU de entrenamiento (%)", xlabel="Época", ylim=(0, 100))
    axes[1].legend(frameon=False, loc="lower right")
    save(fig, "curvas_semillas.pdf")


def channels_plot() -> None:
    """Test IoU against the number of parameters."""
    fig, ax = plt.subplots(figsize=(6.3, 3.2))
    params = [int(runs(c, "1111")[0]["params"]) for c in CHANNELS]
    medians = [statistics.median(column(runs(c, "1111"), "iou")) for c in CHANNELS]
    for c, p in zip(CHANNELS, params):
        ax.scatter([p] * 5, column(runs(c, "1111"), "iou"), s=26, color=BLUE, alpha=0.35,
                   edgecolor="white", linewidth=0.8, zorder=3)
    ax.plot(params, medians, color=BLUE, lw=2, marker="o", markersize=6, zorder=4)
    for c, p, m in zip(CHANNELS, params, medians):
        ax.annotate(f"$c_0$ = {c}", (p, m), textcoords="offset points", xytext=(0, 8), ha="center")
    r = runs(64, "1111")[0]
    trivial = 100 * (int(r["tp"]) + int(r["fn"])) / (4 * 512 * 512)
    ax.axhline(trivial, color=GRAY, lw=1.2, ls="--", zorder=2)
    ax.text(0.99, trivial + 1.5, f"todo marcado como moneda: {trivial:.1f} %".replace(".", ","),
            color=GRAY, ha="right", fontsize=8, transform=ax.get_yaxis_transform())
    ax.set_xscale("log")
    ax.set(ylim=(-3, 108), xlabel="Parámetros entrenables (escala logarítmica)", ylabel="IoU en test (%)")
    save(fig, "canales_iou.pdf")


def channels_curves() -> None:
    """Median training curves of each c0."""
    shades = ["#0b2f5c", "#15508f", "#257de0", "#5f9fe8", "#8dbbef", "#b5d2f5"]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6))
    for c, shade in zip(CHANNELS, shades):
        folder = BASE_DIR if c == 64 else CHANNELS_DIR / f"c0_{c:02d}"
        hs = [history(folder / f"semilla_{s}") for s in range(42, 47)]
        for ax, key in zip(axes, ("loss", "iou")):
            ax.plot(hs[0]["epoca"], np.median([h[key] for h in hs], axis=0), color=shade, lw=1.8,
                    label=f"$c_0$ = {c}")
    axes[0].set(title="Pérdida (BCE)", xlabel="Época", ylim=(0, None))
    axes[1].set(title="IoU de entrenamiento (%)", xlabel="Época", ylim=(0, 100))
    axes[1].legend(frameon=False, loc="center left", bbox_to_anchor=(1, 0.5))
    save(fig, "canales_curvas.pdf")


def skips_plot() -> None:
    """Test IoU against the number of remaining skips, in both removal orders."""
    fig, ax = plt.subplots(figsize=(6.3, 3.2))
    for sequence, color, shift, label in (
            (DEEP_FIRST, BLUE, -0.08, "de la más profunda a la más superficial"),
            (SHALLOW_FIRST, ORANGE, 0.08, "de la más superficial a la más profunda")):
        x = [s.count("1") + shift for s in sequence]
        for xi, s in zip(x, sequence):
            ax.scatter([xi] * 5, column(runs(64, s), "iou"), s=26, color=color, alpha=0.35,
                       edgecolor="white", linewidth=0.8, zorder=3)
        ax.plot(x, [statistics.median(column(runs(64, s), "iou")) for s in sequence], color=color,
                lw=2, marker="o", markersize=6, zorder=4, label=label)
    ax.set_xticks([4, 3, 2, 1, 0])
    ax.invert_xaxis()
    ax.set(ylim=(60, 101), xlabel="Número de skips que quedan", ylabel="IoU en test (%)")
    ax.legend(frameon=False, loc="lower left", title="Orden de eliminación", alignment="left")
    save(fig, "skips_iou.pdf")


def predictions(filename: str, folders: dict[str, Path], names: tuple[str, ...]) -> None:
    """Image, mask and thresholded seed-42 prediction of several configurations."""
    fig, axes = plt.subplots(len(names), 2 + len(folders), squeeze=False,
                             figsize=(6.3, 6.3 / (2 + len(folders)) * len(names) + 0.25))
    for row, name in zip(axes, names):
        row[0].imshow(test_image(name))
        row[1].imshow(test_mask(name), cmap="gray", vmin=0, vmax=1)
        for ax, folder in zip(row[2:], folders.values()):
            ax.imshow(probability(folder / "semilla_42", name) >= 128, cmap="gray", vmin=0, vmax=1)
    for ax, title in zip(axes[0], ["Imagen", "Máscara", *folders]):
        ax.set_title(title, fontsize=8)
    for ax in axes.flat:
        frame(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / filename, dpi=250)
    plt.close(fig)


def rare_cases(name: str = "money_008.png") -> None:
    """Probability and prediction of the two outlier runs."""
    fig, axes = plt.subplots(1, 6, figsize=(6.3, 1.65))
    axes[0].imshow(test_image(name))
    axes[1].imshow(test_mask(name), cmap="gray", vmin=0, vmax=1)
    titles = ["Imagen", "Máscara"]
    for i, (folder, text) in enumerate((("unet_completa_semilla_45", "$c_0$ = 64, s. 45"),
                                        ("canales_c0_08_semilla_44", "$c_0$ = 8, s. 44"))):
        prob = probability(RARE_DIR / folder, name)
        axes[2 + 2 * i].imshow(prob, cmap="magma", vmin=0, vmax=255)
        axes[3 + 2 * i].imshow(prob >= 128, cmap="gray", vmin=0, vmax=1)
        titles += [f"{text}\nprobabilidad", f"{text}\npredicción"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=7.5)
        frame(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "casos_raros.png", dpi=250)
    plt.close(fig)


def train_vs_test() -> None:
    """Final training IoU against test IoU, one point per run."""
    fig, ax = plt.subplots(figsize=(4.2, 3.9))
    ax.plot([0, 100], [0, 100], color="#bdbdbd", lw=1, zorder=1)
    ax.text(45, 47, "mismo IoU en los dos", color=GRAY, fontsize=8, rotation=45,
            rotation_mode="anchor", ha="center")
    groups = (("ablación de skips", GRAY, lambda r: r["skips"] != "1111"),
              ("reducción de canales", ORANGE, lambda r: int(r["c0"]) < 64),
              ("U-Net completa", BLUE, lambda r: r["c0"] == "64" and r["skips"] == "1111"))
    for label, color, member in groups:
        rows = [r for r in ROWS if member(r)]
        ax.scatter(column(rows, "iou_train_final"), column(rows, "iou"), s=34, color=color, alpha=0.75,
                   edgecolor="white", linewidth=0.8, zorder=3, label=f"{label} ({len(rows)})")
    for c0, seed, text, offset in ((64, 45, "completa, s. 45", (4, -20)),
                                   (8, 44, "$c_0$ = 8, s. 44", (-8, 0))):
        r = runs(c0, "1111")[seed - 42]
        ax.annotate(text, (float(r["iou_train_final"]), float(r["iou"])), textcoords="offset points",
                    xytext=offset, ha="right", va="center", fontsize=8)
    ax.set(xlim=(0, 103), ylim=(-3, 103), xlabel="IoU de entrenamiento final (%)", ylabel="IoU en test (%)")
    ax.set_aspect("equal")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    save(fig, "entrenamiento_test.pdf")


def number(value: float, decimals: int = 1) -> str:
    return f"{value:.{decimals}f}".replace(".", "{,}")


def thousands(value: str) -> str:
    return f"{int(value):,}".replace(",", r"\,")


def seeds_table() -> None:
    lines = [f"{r['semilla']} & " + " & ".join(number(float(r[k]), 2) for k in
             ("iou", "dice", "pixel_acc", "iou_train_final")) + r" \\" for r in runs(64, "1111")]
    (TABLES / "semillas.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def config_table(filename: str, configs: list[tuple[str, int, str]]) -> None:
    lines = []
    for label, c0, skips in configs:
        rows = runs(c0, skips)
        iou = column(rows, "iou")
        lines.append(" & ".join([
            label, f"${thousands(rows[0]['params'])}$",
            f"${number(statistics.mean(iou))} \\pm {number(statistics.stdev(iou))}$",
            f"${number(statistics.median(iou))}$", f"${number(min(iou))}$--${number(max(iou))}$",
            f"${number(statistics.median(column(rows, 'iou_train_final')))}$",
            f"${number(statistics.mean(column(rows, 't_entreno_s')))}$"]) + r" \\")
    (TABLES / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")


def resolution_table() -> None:
    """Test IoU left after shrinking the real masks to a coarse grid and enlarging them again."""
    names = sorted(p.name for p in (DATA / "etiquetas_test").glob("*.png"))
    masks = np.stack([test_mask(n) for n in names])
    size = masks.shape[1]
    lines = []
    for grid in (64, 32, 16):
        f = size // grid
        low = masks.reshape(len(masks), grid, f, grid, f).mean((2, 4)).astype("float32")
        cells = [f"${grid} \\times {grid}$"]
        for method in (Image.NEAREST, Image.BILINEAR):
            up = np.stack([np.asarray(Image.fromarray(m).resize((size, size), method)) for m in low]) >= 0.5
            cells.append(number(100 * (up & masks).sum() / (up | masks).sum()))
        lines.append(" & ".join(cells) + r" \\")
    (TABLES / "resolucion.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    dataset_example()
    seed_curves()
    channels_plot()
    channels_curves()
    skips_plot()
    train_vs_test()
    rare_cases()
    predictions("canales_pred.png", {"$c_0$ = 64": BASE_DIR, **{
        f"$c_0$ = {c}": CHANNELS_DIR / f"c0_{c:02d}" for c in (16, 8, 4, 2)}},
        ("money_007.png", "money_008.png"))
    predictions("skips_pred.png", {
        "4 skips": BASE_DIR, "solo nivel 1": SKIPS_DIR / "1000_solo_nivel1",
        "solo nivel 4": SKIPS_DIR / "0001_solo_nivel4", "sin skips": SKIPS_DIR / "0000_sin_skips"},
        ("money_007.png", "money_008.png"))
    seeds_table()
    resolution_table()
    config_table("canales.tex", [(f"$c_0 = {c}$", c, "1111") for c in CHANNELS])
    config_table("skips_profunda.tex", [(rf"\texttt{{{s}}}", 64, s) for s in DEEP_FIRST])
    config_table("skips_superficial.tex", [(rf"\texttt{{{s}}}", 64, s) for s in SHALLOW_FIRST])
