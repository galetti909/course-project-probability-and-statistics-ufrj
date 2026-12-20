import pandas as pd

from ..core.config import HYPOTHESIS_PAIRS, HYPOTHESIS_VARIABLES, SIGNIFICANCE_LEVEL, VARIABLE_BY_KEY, Model
from ..core.data import observations
from ..output.latex import escape, num, write_csv, write_latex
from ..stats.hypothesis import common_gamma_shape, common_normal_variance, gamma_rate_test, normal_mean_test


def _run_test(sample_a, sample_b, model: Model):
    if model is Model.GAMMA:
        shape = common_gamma_shape(sample_a, sample_b)
        return gamma_rate_test(sample_a, sample_b, shape, SIGNIFICANCE_LEVEL)
    variance = common_normal_variance(sample_a, sample_b)
    return normal_mean_test(sample_a, sample_b, variance, SIGNIFICANCE_LEVEL)


def _nuisance_cell(test) -> str:
    symbol = "k" if VARIABLE_BY_KEY[test["variable"]].model is Model.GAMMA else r"\sigma^2"
    return rf"$\hat {symbol} = {num(test['nuisance'])}$"


# One row per test in the CSV; in LaTeX each test is a column, grouped under
# the pair of clients or servers it compares.
def _write_table(table: pd.DataFrame) -> None:
    write_csv("hypothesis_tests", table)

    tests = [test for _, test in table.iterrows()]
    width = len(HYPOTHESIS_VARIABLES)
    pair_header = " & ".join(
        rf"\multicolumn{{{width}}}{{c}}{{{group_a} $\times$ {group_b}}}"
        for group_a, group_b in HYPOTHESIS_PAIRS.values()
    )
    rules = " ".join(
        rf"\cmidrule(lr){{{2 + i * width}-{1 + (i + 1) * width}}}" for i in range(len(HYPOTHESIS_PAIRS))
    )

    def row(label: str, cell) -> list[str]:
        return [label] + [cell(test) for test in tests]

    write_latex(
        "hypothesis_tests",
        [""] + [escape(VARIABLE_BY_KEY[test["variable"]].short_axis_label) for test in tests],
        [
            row("$n_A$ / $n_B$", lambda t: f"{t['n_a']} / {t['n_b']}"),
            row(r"$\bar Y_A$", lambda t: num(t["mean_a"])),
            row(r"$\bar Y_B$", lambda t: num(t["mean_b"])),
            row(r"$\bar Y$", lambda t: num(t["pooled_mean"])),
            row("Parâmetro comum", _nuisance_cell),
            row(r"$W_{\mathrm{obs}}$", lambda t: num(t["statistic"])),
            row("Valor-p", lambda t: num(t["p_value"], 3)),
            row("Decisão", lambda t: "Rejeita $H_0$" if t["rejects_null"] else "Não rejeita $H_0$"),
        ],
        "l" + "r" * len(tests),
        header_above=f" & {pair_header} \\\\ {rules}",
    )


def run(measurements: pd.DataFrame) -> dict:
    rows = []
    for group_column, (group_a, group_b) in HYPOTHESIS_PAIRS.items():
        for variable in HYPOTHESIS_VARIABLES:
            sample_a = observations(measurements, variable, **{group_column: group_a})
            sample_b = observations(measurements, variable, **{group_column: group_b})
            test = _run_test(sample_a, sample_b, variable.model)
            rows.append(
                {
                    "pair": f"{group_a}_vs_{group_b}",
                    "variable": variable.key,
                    "n_a": test.n_a,
                    "n_b": test.n_b,
                    "mean_a": test.mean_a,
                    "mean_b": test.mean_b,
                    "pooled_mean": test.pooled_mean,
                    "nuisance": test.nuisance,
                    "statistic": test.statistic,
                    "critical_value": test.critical_value,
                    "p_value": test.p_value,
                    "rejects_null": test.rejects_null,
                }
            )

    table = pd.DataFrame(rows)
    _write_table(table)
    return {
        f"{row['pair']}/{row['variable']}": {k: v for k, v in row.items() if k not in ("pair", "variable")}
        for row in rows
    }
