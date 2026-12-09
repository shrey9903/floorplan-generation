"""LaTeX tables for the report, generated from results/summary_test.csv (written by analyze.py).

report/table_main.tex   per-group metrics, mean +/- s.d. over seeds
report/table_diff.tex   paired differences (all 150 plans) vs. the baseline and vs. best-of-K
report/table_all.tex    every metric over all 150 plans, mean +/- s.d. over seeds (appendix)
No number in these tables is typed by hand.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
s = pd.read_csv(ROOT / "results/summary_test.csv")
pm = lambda x: str(x).replace("±", r"$\pm$") if pd.notna(x) else "--"
ci = lambda x: str(x).replace("[", "{\\scriptsize[").replace("]", "]}") if pd.notna(x) else "--"

cols = [("Overlap rate", "Overlap$\\downarrow$"), ("Adj. sat.", "Conn.$\\uparrow$"),
        ("Door sat.", "Door$\\uparrow$"), ("Missing rooms", "Miss.$\\downarrow$"),
        ("All satisfied", "All sat.$\\uparrow$"), ("Rectang.", "Rect."),
        ("Diversity", "Div."), ("Time (s)", "Time (s)")]
lines = [r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
         "Method & " + " & ".join(c[1] for c in cols) + r" \\"]
for g in ["8 rooms (held-out size)", "5-7 rooms"]:
    n = int(s[(s.group == g)].n_plans.max())
    lines += [r"\midrule", rf"\multicolumn{{{len(cols)+1}}}{{l}}{{\emph{{{g.replace('5-7', '5--7')}, {n} plans}}}} \\"]
    for _, r in s[s.group == g].iterrows():
        cells = [pm(r[c]) if c != "Diversity" else (f"{r[c]:.1f}" if pd.notna(r[c]) else "--")
                 for c, _ in cols]
        lines.append(r["method"].replace("K=24", "$K{=}24$") + " & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "report/table_main.tex").write_text("\n".join(lines) + "\n")

dcols = [("Overlap rate", "Overlap"), ("Adj. sat.", "Conn."), ("Door sat.", "Door"),
         ("All satisfied", "All satisfied"), ("Diversity", "Diversity")]
a = s[s.group == "all"]
lines = [r"\begin{tabular}{ll" + "r" * len(dcols) + "}", r"\toprule",
         "Comparison & Method & " + " & ".join(c[1] for c in dcols) + r" \\", r"\midrule"]
for _, r in a.iterrows():
    if pd.isna(r.get("All satisfied_diff")):
        continue
    lines.append(r"vs.\ HG++ & " + r["method"].replace("K=24", "$K{=}24$") + " & " +
                 " & ".join(ci(r[c + "_diff"]) for c, _ in dcols) + r" \\")
lines.append(r"\midrule")
for _, r in a.iterrows():
    if pd.notna(r.get("All satisfied_vs_bok")):
        lines.append(r"vs.\ best-of-$K$ & " + r["method"] + " & " +
                     " & ".join(ci(r[c + "_vs_bok"]) for c, _ in dcols) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "report/table_diff.tex").write_text("\n".join(lines) + "\n")

lines = [r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
         "Method & " + " & ".join(c[1] for c in cols) + r" \\", r"\midrule"]
for _, r in s[s.group == "all"].iterrows():
    cells = [pm(r[c]) if c != "Diversity" else (f"{r[c]:.1f}" if pd.notna(r[c]) else "--")
             for c, _ in cols]
    lines.append(r["method"].replace("K=24", "$K{=}24$") + " & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "report/table_all.tex").write_text("\n".join(lines) + "\n")
print("tables written")
