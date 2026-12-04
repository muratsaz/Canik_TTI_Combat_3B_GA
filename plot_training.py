"""Elitizmli ve elitizmsiz GA kollarının eğitim eğrilerini çizer.

Matplotlib kuruluysa PNG, değilse ek bağımlılık gerektirmeyen temiz bir SVG üretir.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


VARIANTS = {
    "elite": ("Elitizm var (k=2)", "#0f766e", "-"),
    "none": ("Elitizm yok", "#c2410c", "--"),
}
METRICS = ("mean_fitness", "best_fitness", "best_solved_fraction")


def read_history(path: Path):
    samples = {v: {} for v in VARIANTS}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (int(row["seed"]), int(row["generation"]))
            samples[row["variant"]][key] = tuple(float(row[m]) for m in METRICS)
    seeds = sorted({s for s, _ in samples["elite"]})
    generations = sorted({g for _, g in samples["elite"]})
    data = {
        v: np.array([[samples[v][s, g] for g in generations] for s in seeds])
        for v in VARIANTS
    }
    return generations, seeds, data


def plot_svg(history: Path, output: Path) -> None:
    generations, seeds, data = read_history(history)
    titles = ("Popülasyon ortalama uygunluk", "Neslin en iyi uygunluğu", "En iyi bireyin tam çözüm oranı")
    W, H = 1140, 390
    panel_w, panel_h = 315, 220
    top_y = 95
    xs_left = [70, 435, 800]
    max_g = max(generations[-1], 1)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Segoe UI,Arial,sans-serif;fill:#1e293b}</style>',
        '<text x="70" y="36" font-size="20" font-weight="700">Canik TTI Combat · Genetik Algoritma ve Elitizm</text>',
        f'<text x="70" y="58" font-size="12" fill="#475569">{len(seeds)} eşleştirilmiş başlangıç tohumu · 48 eğitim senaryosu</text>',
        '<line x1="780" y1="30" x2="808" y2="30" stroke="#0f766e" stroke-width="3"/>',
        '<text x="815" y="34" font-size="12">Elitizm var (k=2)</text>',
        '<line x1="940" y1="30" x2="968" y2="30" stroke="#c2410c" stroke-width="3" stroke-dasharray="6,4"/>',
        '<text x="975" y="34" font-size="12">Elitizm yok</text>',
    ]

    for idx, x0 in enumerate(xs_left):
        lines.append(f'<text x="{x0}" y="{top_y - 12}" font-size="13" font-weight="600">{titles[idx]}</text>')
        for step in range(6):
            yv = step / 5
            py = top_y + panel_h * (1 - yv)
            lines.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x0 + panel_w}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
            if idx == 0:
                lines.append(f'<text x="{x0 - 10}" y="{py + 4:.1f}" font-size="11" fill="#64748b" text-anchor="end">%{int(yv*100)}</text>')
        lines.append(f'<line x1="{x0}" y1="{top_y}" x2="{x0}" y2="{top_y + panel_h}" stroke="#64748b" stroke-width="1.2"/>')
        lines.append(f'<line x1="{x0}" y1="{top_y + panel_h}" x2="{x0 + panel_w}" y2="{top_y + panel_h}" stroke="#64748b" stroke-width="1.2"/>')
        for gx in (0, 15, 30, 45, max_g):
            px = x0 + (gx / max_g) * panel_w
            lines.append(f'<text x="{px:.1f}" y="{top_y + panel_h + 18}" font-size="11" fill="#64748b" text-anchor="middle">{gx}</text>')
        lines.append(f'<text x="{x0 + panel_w / 2:.1f}" y="{top_y + panel_h + 38}" font-size="12" fill="#475569" text-anchor="middle">Nesil</text>')

        for variant, (_, color, ls) in VARIANTS.items():
            vals = data[variant][:, :, idx]
            mean_v = np.mean(vals, axis=0)
            q25, q75 = np.quantile(vals, [0.25, 0.75], axis=0)
            poly_top = [f"{x0 + (g / max_g) * panel_w:.1f},{top_y + panel_h * (1 - q75[i]):.1f}" for i, g in enumerate(generations)]
            poly_bot = [f"{x0 + (g / max_g) * panel_w:.1f},{top_y + panel_h * (1 - q25[i]):.1f}" for i, g in reversed(list(enumerate(generations)))]
            lines.append(f'<polygon points="{" ".join(poly_top + poly_bot)}" fill="{color}" fill-opacity="0.14"/>')
            pts = " ".join(f"{x0 + (g / max_g) * panel_w:.1f},{top_y + panel_h * (1 - mean_v[i]):.1f}" for i, g in enumerate(generations))
            dash = ' stroke-dasharray="6,4"' if ls == "--" else ""
            lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.4"{dash} points="{pts}"/>')

    lines.append('<text x="70" y="375" font-size="11" fill="#64748b">Çizgiler 8 koşu ortalamasını, gölgeli alanlar 25.–75. yüzdelikler arasını gösterir.</text>')
    lines.append("</svg>\n")
    output.write_text("\n".join(lines), encoding="utf-8")


def plot(history: Path, output: Path | None) -> Path:
    try:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        from matplotlib.ticker import MaxNLocator, PercentFormatter
    except ImportError:
        svg_out = output if (output and output.suffix.lower() == ".svg") else history.with_name("egitim_egrisi.svg")
        plot_svg(history, svg_out)
        return svg_out

    generations, seeds, data = read_history(history)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.78, bottom=0.20, wspace=0.12)
    fig.text(0.06, 0.92, "Canik TTI Combat · Genetik Algoritma ve Elitizm", fontsize=17, weight="bold", color="#182230")
    fig.text(0.06, 0.86, f"{len(seeds)} eşleştirilmiş başlangıç tohumu · 48 eğitim senaryosu", fontsize=10, color="#475569")

    titles = ("Popülasyon ortalama uygunluk", "Neslin en iyi uygunluğu", "En iyi bireyin tam çözüm oranı")
    for idx, ax in enumerate(axes):
        for variant, (label, color, ls) in VARIANTS.items():
            vals = data[variant][:, :, idx]
            q25, q75 = np.quantile(vals, [0.25, 0.75], axis=0)
            ax.fill_between(generations, q25, q75, color=color, alpha=0.16, linewidth=0)
            ax.plot(generations, np.mean(vals, axis=0), label=label, color=color, ls=ls, lw=2.1)
        ax.set_title(titles[idx], loc="left", fontsize=11, pad=8)
        ax.set_xlabel("Nesil")
        ax.set_ylim(0, 1.03)
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["right", "top"]].set_visible(False)

    axes[0].set_ylabel("Oran / Uygunluk")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.98, 0.96), ncol=2, frameon=False)
    fig.text(0.06, 0.05, "Çizgiler 8 koşu ortalamasını, gölgeli bantlar 25.–75. yüzdelikler arasını gösterir.", fontsize=9, color="#475569")
    png_out = output or history.with_name("egitim_egrisi.png")
    fig.savefig(png_out, dpi=175, facecolor="white")
    plt.close(fig)
    return png_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path, nargs="?", default=Path("run1/history.csv"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    created = plot(args.history, args.output)
    print(f"Grafik kaydedildi: {created}")
