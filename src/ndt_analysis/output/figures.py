from matplotlib import pyplot as plt

from ..core.config import FIGURE_FORMATS, FIGURE_PNG_DPI, FIGURES_DIR


def save_figure(fig, name: str) -> None:
    for extension in FIGURE_FORMATS:
        folder = FIGURES_DIR / extension
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / f"{name}.{extension}", dpi=FIGURE_PNG_DPI)
    plt.close(fig)
