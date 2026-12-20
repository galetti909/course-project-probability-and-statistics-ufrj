import math

import pandas as pd

from ..core.config import TABLES_DIR

_SPECIAL_CHARACTERS = {"%": r"\%", "&": r"\&", "#": r"\#", "_": r"\_", "$": r"\$"}


def escape(text: str) -> str:
    return "".join(_SPECIAL_CHARACTERS.get(char, char) for char in text)


# siunitx's \num{} applies the report's locale (decimal comma, digit grouping).
def num(value: float, significant: int = 4) -> str:
    if value == 0:
        return r"\num{0}"
    magnitude = math.floor(math.log10(abs(value)))
    if magnitude < -4 or magnitude >= 9:
        return rf"\num{{{value:.{significant - 1}e}}}"
    decimals = max(0, significant - 1 - magnitude)
    return rf"\num{{{value:.{decimals}f}}}"


def write_csv(name: str, table: pd.DataFrame) -> None:
    path = TABLES_DIR / "csv" / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)


def write_latex(
    name: str,
    header: list[str],
    rows: list[list[str]],
    column_format: str,
    group_first_column: bool = False,
    header_above: str | None = None,
) -> None:
    # With `group_first_column`, a \midrule separates rows whose first cell
    # changes (e.g. two clients) and repeated first cells are left blank.
    lines = [rf"\begin{{tabular}}{{{column_format}}}", r"\toprule"]
    if header_above:
        lines.append(header_above)
    lines += [" & ".join(header) + r" \\", r"\midrule"]
    for index, row in enumerate(rows):
        cells = list(row)
        if group_first_column and index > 0:
            if cells[0] == rows[index - 1][0]:
                cells[0] = ""
            else:
                lines.append(r"\midrule")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]

    path = TABLES_DIR / "tex" / f"{name}.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
