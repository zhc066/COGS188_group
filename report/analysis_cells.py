# Code cells of FinalProject_Chen_Wang_Merino.ipynb. scripts/build_report.py places each "# %% name"
# block at the matching "%% nb:code name" marker in report/FinalProject_Chen_Wang_Merino.tex.
# Running the notebook writes every table and figure of the PDF to report/tables and report/figures.

# %% setup
import gzip
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from scipy.stats import binomtest, wilcoxon

from timetabling.instance import DAYS, PERIODS_PER_DAY, Instance
from timetabling.score import evaluate

REPORT = Path("report")
for folder in ("tables", "figures"):
    (REPORT / folder).mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "figure.dpi": 120, "savefig.bbox": "tight"})
WIDTH = 6.9  # printed text width in inches, so figure fonts keep their size in the PDF
NAMES = {"Greedy": "Greedy", "HC": "Hill climbing", "SA": "Simulated annealing", "GA": "Genetic algorithm",
         "SA-HC": "Two-stage (SA, then HC)"}
# Color, marker, line style, and hatch per method, so the figures also read in grayscale.
STYLE = {"Greedy": ("#7f7f7f", "s", ":", ""), "HC": ("#0072B2", "o", "-", "////"), "SA": ("#D55E00", "^", "--", "...."),
         "GA": ("#009E73", "D", "-.", "xxxx"), "SA-HC": ("#CC79A7", "P", (0, (5, 1, 1, 1)), "\\\\\\\\")}
METHODS = ["Greedy", "HC", "SA", "GA"]
SEARCH = ["HC", "SA", "GA"]
_numbers = {"Table": 0, "Figure": 0}


def _tex(text):
    """Escape text for LaTeX; anything between dollar signs is left as math."""
    parts = str(text).split("$")
    for i in range(0, len(parts), 2):
        for char in "&%#_":
            parts[i] = parts[i].replace(char, "\\" + char)
    return "$".join(parts)


def _plain(text):
    """Table text for the notebook, where math inside an HTML table is not rendered."""
    return re.sub(r"\\times 10\^\{(.+?)\}", r"× 10^\1", str(text)).replace("$", "")


def show_table(df, name, caption):
    """Display a numbered table of preformatted strings and write report/tables/<name>.tex."""
    _numbers["Table"] += 1
    display(Markdown(f"**Table {_numbers['Table']}.** {caption}"))
    grouped = isinstance(df.columns, pd.MultiIndex)
    shown = df.map(_plain)
    shown.index = pd.Index([_plain(label) for label in df.index], name=_plain(df.index.name or ""))
    shown.columns = (pd.MultiIndex.from_tuples([tuple(_plain(part) for part in column) for column in df.columns])
                     if grouped else [_plain(column) for column in df.columns])
    display(shown)
    lines = [r"\begin{table}[!htbp]\centering\small", rf"\caption{{{_tex(caption)}}}\label{{tab:{name}}}",
             rf"\begin{{tabular}}{{@{{}}l{'r' * df.shape[1]}@{{}}}}", r"\toprule"]
    if grouped:
        spans, start = [], 2
        for group in dict.fromkeys(df.columns.get_level_values(0)):
            width = int((df.columns.get_level_values(0) == group).sum())
            spans.append((group, start, start + width - 1))
            start += width
        lines.append(" & " + " & ".join(rf"\multicolumn{{{b - a + 1}}}{{c}}{{{_tex(g)}}}" for g, a, b in spans) + r"\\")
        lines.append(" ".join(rf"\cmidrule(lr){{{a}-{b}}}" for g, a, b in spans if g))
    heads = df.columns.get_level_values(-1)
    lines.append(" & ".join([_tex(df.index.name or "")] + [_tex(h) for h in heads]) + r"\\ \midrule")
    for label, row in df.iterrows():
        lines.append(" & ".join([_tex(label)] + [_tex(v) for v in row]) + r"\\")
    lines.append(r"\bottomrule\end{tabular}\end{table}")
    (REPORT / "tables" / f"{name}.tex").write_text("\n".join(lines) + "\n")


def show_figure(fig, name, caption, width=1.0):
    """Display a numbered figure and write report/figures/<name>.pdf with its LaTeX wrapper."""
    _numbers["Figure"] += 1
    fig.savefig(REPORT / "figures" / f"{name}.pdf", metadata={"CreationDate": None})
    (REPORT / "figures" / f"{name}.tex").write_text(
        r"\begin{figure}[!htbp]\centering" + rf"\includegraphics[width={width}\linewidth]{{{name}.pdf}}"
        + rf"\caption{{{_tex(caption)}}}\label{{fig:{name}}}" + r"\end{figure}" + "\n")
    plt.show()
    display(Markdown(f"**Figure {_numbers['Figure']}.** {caption}"))


def pct(x, digits=1):
    return "—" if pd.isna(x) else f"{100 * x:.{digits}f}"


def num(x, digits=3):
    return "—" if pd.isna(x) else f"{x:.{digits}f}".replace("-", "−")


def pvalue(p):
    if p >= 0.0001:
        return f"{p:.4f}"
    mantissa, exponent = f"{p:.1e}".split("e")
    return rf"${mantissa} \times 10^{{{int(exponent)}}}$"


def load_runs(instances, runs):
    """Greedy starts and search runs in one frame with feasibility and penalty per meeting."""
    keys = ["instance", "n_courses", "u_target"]
    greedy = (instances[keys + ["greedy_H", "greedy_S", "L"]]
              .rename(columns={"greedy_H": "H", "greedy_S": "S"}).assign(method="Greedy", seed=0))
    search = runs.merge(instances[keys + ["greedy_H", "greedy_S"]], on="instance")
    both = pd.concat([greedy, search], ignore_index=True)
    both["feasible"] = both["H"] == 0
    both["SL"] = both["S"] / both["L"]
    return both


def per_instance(frame, method):
    """One row per instance: feasible in every run, solved (at least two feasible runs), and median penalty.

    The medians cover every run, so penalty comparisons must first keep the instances with all_feasible."""
    d = frame[frame["method"] == method]
    return d.groupby("instance").agg(all_feasible=("feasible", "all"), solved=("feasible", lambda f: f.sum() >= 2),
                                     SL=("SL", "median"), S=("S", "median"), L=("L", "first"))


def stratified_bootstrap(by_instance, rng, repeats=10_000):
    """Resample instances within each size x utilization cell; all methods share the draws."""
    boot = np.zeros((repeats, by_instance.shape[1]))
    for _, group in by_instance.groupby(level=["n_courses", "u_target"]):
        draws = rng.integers(len(group), size=(repeats, len(group)))
        boot += group.to_numpy()[draws].sum(axis=1)
    return pd.DataFrame(boot / len(by_instance), columns=by_instance.columns)


inst = pd.read_csv("results/instances.csv")
runs = pd.read_csv("results/runs.csv")
test = inst[inst["split"] == "test"].copy()
dev = inst[inst["split"] == "dev"].copy()
allr = load_runs(test, runs)
stoch = allr[allr["method"] != "Greedy"]
print(f"{len(test)} test instances, {len(runs)} search runs, {len(dev)} development instances")

# %% instances
test = test.assign(median_capacity=[np.median(Instance.load(f"data/instances/test/{i}.json").room_capacity)
                                    for i in test["instance"]])
cells = test.groupby(["n_courses", "u_target"]).agg(
    utilization=("u_realized", "mean"), rooms=("R", "mean"), meetings=("L", "mean"),
    density=("conflict_density", "mean"), availability=("mean_availability", "mean"),
    capacity=("median_capacity", "median"), rejections=("rejections", "sum"),
    greedy=("greedy_H", lambda h: (h == 0).mean()))
table = pd.DataFrame({"Realized $u$": cells["utilization"].map(lambda v: num(v, 2)),
                      "Rooms": cells["rooms"].map(lambda v: num(v, 1)),
                      "Meetings": cells["meetings"].map(lambda v: num(v, 1)),
                      "Density": cells["density"].map(lambda v: num(v, 2)),
                      "Availability": cells["availability"].map(lambda v: num(v, 2)),
                      "Capacity": cells["capacity"].map(lambda v: num(v, 1)),
                      "Rejections": cells["rejections"].map(str),
                      "Greedy (%)": cells["greedy"].map(lambda v: pct(v, 0))})
table.index = pd.Index([f"{n}, ${u}$" for n, u in cells.index], name="Courses, target $u$")
show_table(table, "instances", "Held-out instances by size and target utilization, 15 per row: means of realized "
           "utilization, rooms, meetings, conflict density (share of course pairs that share an instructor or a "
           "cohort), and availability (share of periods an instructor can teach); the median over instances of "
           "each instance's median room capacity; rejected generation attempts; and the share of instances whose "
           "greedy timetable (Proposed Solution) is feasible.")
pooled = {u: float(np.median([c for i in test[test["u_target"] == u]["instance"]
                              for c in Instance.load(f"data/instances/test/{i}.json").room_capacity]))
          for u in (0.4, 0.6, 0.8)}
print("median capacity pooled over all rooms at each target utilization:",
      ", ".join(f"{u}: {c:g} seats" for u, c in pooled.items()))

# %% timetable
example_id = test.loc[(test["n_courses"] == 20) & (test["u_target"] == 0.4) & (test["greedy_H"] == 0),
                      "instance"].sort_values().iloc[0]
folder = Path("data/instances/test")
example = Instance.load(folder / f"{example_id}.json")
assignment = json.loads((folder / f"{example_id}.greedy.json").read_text())
score = evaluate(example, **assignment)
assert score["H"] == 0 and len(assignment["period"]) == example.L
slots = [[] for _ in range(DAYS * PERIODS_PER_DAY)]
for course, room, period in zip(example.meeting_course, assignment["room"], assignment["period"]):
    slots[period].append((room, course))
fig, ax = plt.subplots(figsize=(WIDTH, 3.3))
ax.set_axis_off()
grid = [["\n".join(f"C{c + 1:02d} · R{r + 1}" for r, c in sorted(slots[d * PERIODS_PER_DAY + s])) or "—"
         for d in range(DAYS)] for s in range(PERIODS_PER_DAY)]
drawn = ax.table(cellText=grid, colLabels=["Mon", "Tue", "Wed", "Thu", "Fri"],
                 rowLabels=[f"Period {s + 1}" for s in range(PERIODS_PER_DAY)], cellLoc="center",
                 bbox=[0.09, 0, 0.91, 1])
drawn.auto_set_font_size(False)
drawn.set_fontsize(7.5)
for (row, col), cell in drawn.get_celld().items():
    cell.set_edgecolor("#b7c5ca")
    if row == 0 or col == -1:
        cell.set_facecolor("#e6eef0")
show_figure(fig, "weekly-timetable",
            f"The greedy timetable for held-out instance {example_id}: {example.L} meetings of {example.N} courses "
            f"in {example.R} rooms, no hard violations, preference penalty {score['S']} "
            f"($G = {score['G']}$, $U = {score['U']}$, $C = {score['C']}$). Each entry is a course and its room; "
            "a dash marks a period without meetings.")

# %% tuning
with open("results/selected_params.json") as f:
    chosen = json.load(f)
settings = {
    "SA": ("accept_rate", "final_ratio", "Target acceptance rate", "Final / initial temperature"),
    "GA": ("pop_size", "mutation_strength", "Population size", "Expected mutations per child"),
}
dev_greedy = dev.set_index("instance")
baseline = 3 * int((dev_greedy["greedy_H"] == 0).sum())
grids, tuning_rows, frames = {}, [], {}
for method, (row_key, col_key, _, _) in settings.items():
    tuning = pd.read_csv(f"results/tuning_{method}.csv")
    tuning = pd.concat([tuning, tuning["params"].apply(json.loads).apply(pd.Series)], axis=1)
    tuning["feasible"] = tuning["H"] == 0
    tuning["feasible_start"] = tuning["instance"].map(dev_greedy["greedy_H"]) == 0
    tuning["unchanged"] = tuning["S"] == tuning["instance"].map(dev_greedy["greedy_S"])
    frames[method] = tuning
    grids[method] = tuning.pivot_table(index=row_key, columns=col_key, values="feasible", aggfunc="sum")
    best = tuning[(tuning[row_key] == chosen[method][row_key]) & (tuning[col_key] == chosen[method][col_key])]
    start_ok = best[best["feasible_start"]]
    tuning_rows.append({"Method": NAMES[method], "Feasible runs": f"{best['feasible'].sum()} of {len(best)}",
                        "Runner-up feasible runs": f"{np.sort(grids[method].to_numpy().ravel())[-2]} of {len(best)}",
                        "Repaired runs": f"{best['feasible'].sum() - baseline} of {len(best) - baseline}",
                        "Greedy penalty retained": f"{start_ok['unchanged'].sum()} of {len(start_ok)}"})

fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.35), layout="constrained")
for ax, (method, (row_key, col_key, ylabel, xlabel)) in zip(axes, settings.items()):
    grid = grids[method]
    image = ax.imshow(grid.to_numpy(), cmap="Greens", vmin=baseline - 2, vmax=baseline + 9)
    ax.set_xticks(range(len(grid.columns)), grid.columns)
    ax.set_yticks(range(len(grid.index)), grid.index)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=NAMES[method])
    for row, values in enumerate(grid.to_numpy()):
        for col, count in enumerate(values):
            selected = (grid.index[row], grid.columns[col]) == (chosen[method][row_key], chosen[method][col_key])
            ax.text(col, row, f"{count}", ha="center", va="center", fontweight="bold" if selected else "normal",
                    color="white" if count > baseline + 4 else "black")
            if selected:
                ax.add_patch(plt.Rectangle((col - 0.5, row - 0.5), 1, 1, fill=False, lw=1.6, ec="black"))
fig.colorbar(image, ax=axes, shrink=0.85, label="Feasible development runs (of 81)")
show_figure(fig, "development-tuning",
            f"Feasible development runs out of 81 for each configuration. Because {baseline} runs start from a "
            f"feasible greedy timetable, a count of {baseline} means no run was repaired. Boxes mark the selected "
            "settings.")
show_table(pd.DataFrame(tuning_rows).set_index("Method"), "tuning",
           "The selected settings on the development instances: feasible runs, the best count among the other "
           "settings, repairs of the 18 infeasible-start runs, and feasible-start runs that returned the "
           "greedy start's penalty.")

# The feasibility-first rule and preference quality: the selected annealing setting against a cooler one.
tuning_compare = {}
for label, setting in (("selected", chosen["SA"]), ("cooler", {"accept_rate": 0.2, "final_ratio": 0.01})):
    d = frames["SA"][(frames["SA"]["accept_rate"] == setting["accept_rate"])
                     & (frames["SA"]["final_ratio"] == setting["final_ratio"])]
    ok = d[d["feasible_start"]]
    tuning_compare[label] = {"feasible": int(d["feasible"].sum()), "improved": int((~ok["unchanged"]).sum()),
                             "feasible_starts": len(ok)}
    print(f"{label} annealing setting (target acceptance {setting['accept_rate']}, temperature ratio "
          f"{setting['final_ratio']}): {tuning_compare[label]['feasible']} of 81 runs feasible; greedy penalty "
          f"improved in {tuning_compare[label]['improved']} of {tuning_compare[label]['feasible_starts']} "
          "feasible-start runs")

# Acceptance rates of the selected setting (scripts/acceptance_diagnostic.py, development instances).
acceptance = pd.read_csv("results/acceptance_diagnostic.csv")
print(f"{len(acceptance)} diagnostic runs: moves that raise H were accepted in "
      f"{int((acceptance['accept_rate_hard'] > 0).sum())}; median acceptance of worsening moves that leave H "
      f"unchanged {acceptance['accept_rate_soft'].median():.3f}")

# %% feasibility
rates = allr.pivot_table(index="method", columns="u_target", values="feasible", aggfunc="mean").loc[METHODS]
counts = allr.groupby("method")["feasible"].agg(["sum", "size"]).loc[METHODS]
table = rates.map(pct)
table.columns = [f"$u = {u}$" for u in rates.columns]
table["Overall"] = (counts["sum"] / counts["size"]).map(pct)
table["Feasible runs"] = [f"{s} of {n}" for s, n in counts.to_numpy()]
table.index = pd.Index([NAMES[m] for m in METHODS], name="Method")
show_table(table, "feasibility", "Held-out feasibility rate (%) by target utilization $u$. Greedy has one run "
           "per instance; each search method has three.")

fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.25), sharey=True, layout="constrained")
for ax, n in zip(axes, sorted(allr["n_courses"].unique())):
    sub = allr[allr["n_courses"] == n]
    for m in METHODS:
        color, marker, line, _ = STYLE[m]
        rate = 100 * sub[sub["method"] == m].groupby("u_target")["feasible"].mean()
        ax.plot(rate.index, rate.values, marker=marker, ls=line, color=color, ms=4, lw=1.2, label=NAMES[m])
    ax.set(title=f"{n} courses", xlabel="Target utilization $u$", xticks=[0.4, 0.6, 0.8])
    ax.grid(alpha=0.25)
axes[0].set_ylabel("Feasible runs (%)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
show_figure(fig, "held-out-feasibility",
            "Held-out feasibility by course count and target utilization. Each point covers 15 instances.")

# %% bootstrap
rng = np.random.default_rng(188)
repeats = 10_000
by_instance = allr.pivot_table(index=["n_courses", "u_target", "instance"],
                               columns="method", values="feasible", aggfunc="mean")[METHODS]
boot = stratified_bootstrap(by_instance, rng, repeats)


def interval(label, point, samples, digits):
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"Measure": label, "Estimate": num(point, digits), "95% interval": f"{num(low, digits)} to {num(high, digits)}"}


summary = [interval(f"{NAMES[m]} feasibility (%)", 100 * by_instance[m].mean(), 100 * boot[m], 1) for m in METHODS]
for a, b in [("GA", "SA"), ("GA", "HC"), ("SA", "HC")]:
    summary.append(interval(f"{a} − {b} feasibility (percentage points)",
                            100 * (by_instance[a] - by_instance[b]).mean(), 100 * (boot[a] - boot[b]), 1))
sa, ga = per_instance(allr, "SA"), per_instance(allr, "GA")
both = sa["all_feasible"] & ga["all_feasible"]
diff = ((sa.loc[both, "S"] - ga.loc[both, "S"]) / sa.loc[both, "L"]).to_numpy()
draws = rng.integers(len(diff), size=(repeats, len(diff)))
summary.append(interval("SA − GA penalty per meeting ($S/L$), 96 jointly feasible instances", diff.mean(),
                        diff[draws].mean(axis=1), 4))
show_table(pd.DataFrame(summary).set_index("Measure"), "bootstrap",
           "Held-out estimates with 95% percentile intervals from 10,000 instance-level bootstrap samples "
           "(HC hill climbing, SA simulated annealing, GA genetic algorithm).")

# %% penalty
feasible = allr[allr["feasible"]]
all_runs = feasible.pivot_table(index="method", columns="u_target", values="SL", aggfunc="mean").loc[METHODS]
started_ok = feasible[(feasible["method"] == "Greedy") | (feasible["greedy_H"] == 0)]
same_set = started_ok.pivot_table(index="method", columns="u_target", values="SL", aggfunc="mean").loc[METHODS]
repaired = stoch[(stoch["greedy_H"] > 0) & stoch["feasible"]].groupby("method")["SL"].agg(["size", "mean"])
columns = pd.MultiIndex.from_tuples(
    [("All feasible runs", f"${u}$") for u in all_runs.columns]
    + [("Feasible greedy start", f"${u}$ ") for u in same_set.columns]
    + [("Repaired runs", "Runs"), ("Repaired runs", "$S/L$")])
rows = []
for m in METHODS:
    fixed = [f"{int(repaired.loc[m, 'size'])}", num(repaired.loc[m, "mean"])] if m in repaired.index else ["—", "—"]
    rows.append([num(v) for v in all_runs.loc[m]] + [num(v) for v in same_set.loc[m]] + fixed)
table = pd.DataFrame(rows, columns=columns, index=pd.Index([NAMES[m] for m in METHODS], name="Method"))
show_table(table, "penalty", "Mean preference penalty per meeting ($S/L$) of feasible runs by target utilization "
           "$u$: all feasible runs, runs on the 87 instances whose greedy start was feasible, and runs that "
           "repaired an infeasible start. Greedy repairs nothing, so its last two cells are empty.")

# The figure uses the instances with a feasible greedy start, where every run of every method is feasible,
# so the four boxes at each utilization level describe the same instances.
assert started_ok.groupby("method")["instance"].nunique().eq(started_ok["instance"].nunique()).all()
fig, ax = plt.subplots(figsize=(WIDTH * 0.8, 2.15), layout="constrained")
position, ticks = 0, []
for u in [0.4, 0.6, 0.8]:
    for m in METHODS:
        values = started_ok[(started_ok["u_target"] == u) & (started_ok["method"] == m)]["SL"]
        box = ax.boxplot(values, positions=[position], widths=0.65, patch_artist=True, showfliers=False,
                         medianprops={"color": "black"})
        box["boxes"][0].set(facecolor=STYLE[m][0], hatch=STYLE[m][3])
        position += 1
    ticks.append(position - 2.5)
    position += 1
ax.set_xticks(ticks, ["$u = 0.4$", "$u = 0.6$", "$u = 0.8$"])
ax.set_ylabel("$S/L$")
fig.legend([plt.Rectangle((0, 0), 1, 1, facecolor=STYLE[m][0], hatch=STYLE[m][3], edgecolor="black", lw=0.5)
            for m in METHODS], [NAMES[m] for m in METHODS], ncols=4, loc="outside lower center")
show_figure(fig, "preference-penalties",
            f"Penalty per meeting on the {started_ok['instance'].nunique()} held-out instances with a feasible greedy "
            "start, where every run of every method is feasible. Boxes show quartiles and whiskers the most extreme "
            "values within 1.5 interquartile ranges; points beyond the whiskers are not drawn.", width=0.8)

# %% paired
def paired(frame, a, b):
    x, y = per_instance(frame, a), per_instance(frame, b)
    joined = x.join(y, lsuffix="_a", rsuffix="_b")
    both = joined[joined["all_feasible_a"] & joined["all_feasible_b"]]
    # Subtract the median penalties before dividing by the meeting count, so equal differences stay tied.
    diff = (both["S_a"] - both["S_b"]) / both["L_a"]
    only_a = int((joined["solved_a"] & ~joined["solved_b"]).sum())
    only_b = int((~joined["solved_a"] & joined["solved_b"]).sum())
    return {"joint": len(both), "a_lower": int((diff < 0).sum()), "ties": int((diff == 0).sum()),
            "b_lower": int((diff > 0).sum()), "mean": diff.mean(), "median": diff.median(),
            "wilcoxon": wilcoxon(diff, zero_method="pratt").pvalue,
            "only_a": only_a, "only_b": only_b,
            "mcnemar": binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else float("nan")}


PAIRS = [("SA", "GA"), ("SA", "HC"), ("GA", "HC")]
pairs = pd.DataFrame({f"{a} − {b}": paired(allr, a, b) for a, b in PAIRS}).T
ordered = pairs["mcnemar"].sort_values()
pairs["holm"] = (ordered * np.arange(len(ordered), 0, -1)).cummax().clip(upper=1).reindex(pairs.index)
labels = {"joint": "Jointly feasible instances", "a_lower": "First method lower $S/L$", "ties": "Ties",
          "b_lower": "Second method lower $S/L$", "mean": "Mean paired difference in $S/L$",
          "median": "Median paired difference in $S/L$", "wilcoxon": "Wilcoxon $p$",
          "only_a": "Solved by first method only", "only_b": "Solved by second method only",
          "mcnemar": "McNemar $p$ (uncorrected)", "holm": "McNemar $p$ (Holm)"}
formats = {"mean": lambda v: num(v, 4), "median": lambda v: num(v, 4), "wilcoxon": pvalue,
           "mcnemar": lambda v: f"{v:.4f}", "holm": lambda v: f"{v:.4f}"}
table = pd.DataFrame({labels[k]: [formats.get(k, lambda v: f"{int(v)}")(v) for v in pairs[k]] for k in labels},
                     index=pairs.index).T
table.index.name = "Comparison (first − second)"
show_table(table, "paired", "Paired comparisons on held-out instances. Penalty rows use instances where both "
           "methods were feasible in all three runs and compare per-instance median $S/L$; an instance is solved "
           "when at least two of three runs are feasible.")

# How many SA-GA ties are both methods handing back the greedy timetable's penalty?
sa_ga = per_instance(allr, "SA").join(per_instance(allr, "GA"), lsuffix="_sa", rsuffix="_ga")
tied = sa_ga[sa_ga["all_feasible_sa"] & sa_ga["all_feasible_ga"] & (sa_ga["SL_sa"] == sa_ga["SL_ga"])].index
start = test.set_index("instance")
greedy_sl = start.loc[tied, "greedy_S"] / start.loc[tied, "L"]
ties_at_start = int(((sa_ga.loc[tied, "SL_sa"] == greedy_sl) & (start.loc[tied, "greedy_H"] == 0)).sum())
unchanged = stoch[stoch["greedy_H"] == 0].assign(same=lambda d: d["S"] == d["greedy_S"])
six_unchanged = int(unchanged[unchanged["method"].isin(["SA", "GA"]) & unchanged["instance"].isin(tied)]
                    .groupby("instance")["same"].all().sum())
print(f"{len(tied)} SA-GA ties: {ties_at_start} with both medians equal to the greedy penalty, "
      f"{six_unchanged} with all six runs returning it")
improved = {m: int((d.groupby("instance")["S"].median() < d.groupby("instance")["greedy_S"].first()).sum())
            for m, d in unchanged.groupby("method")}
for m, d in unchanged.groupby("method"):
    print(f"{NAMES[m]}: returned the greedy penalty in {int(d['same'].sum())} of {len(d)} feasible-start runs; "
          f"median penalty below greedy on {improved[m]} of {d['instance'].nunique()} feasible-start instances")

# %% hypothesis1
sa, hc = per_instance(allr, "SA"), per_instance(allr, "HC")
joint = sa.join(hc, lsuffix="_sa", rsuffix="_hc")
joint = joint[joint["all_feasible_sa"] & joint["all_feasible_hc"]].join(start[["n_courses", "u_target"]])
# Subtract the median penalties before dividing by the meeting count, so equal differences stay tied.
joint["diff"] = (joint["S_sa"] - joint["S_hc"]) / joint["L_sa"]
# Post hoc breakdown of HC wins by the feasibility of the greedy start.
initially_feasible = start.loc[joint.index, "greedy_H"] == 0
for feasible, expected in [(True, (85, 87)), (False, (8, 8))]:
    delta = joint.loc[initially_feasible == feasible, "diff"]
    wins = int((delta > 0).sum())
    assert (wins, len(delta)) == expected
    group = "initially feasible" if feasible else "initially infeasible"
    print(f"HC lower than SA on {wins}/{len(delta)} {group} instances in the held-out paired sample (post hoc)")

cells = joint.groupby(["n_courses", "u_target"])["diff"].agg(["size", "median"])
table = pd.DataFrame({(f"$u = {u}$", stat): [f"{int(cells.loc[(n, u), 'size'])}" if stat == "Instances"
                                              else num(cells.loc[(n, u), "median"]) for n in (20, 40, 60)]
                      for u in (0.4, 0.6, 0.8) for stat in ("Instances", "Median")},
                     index=pd.Index(["20 courses", "40 courses", "60 courses"], name="Size"))
show_table(table, "hypothesis1", "Paired penalty difference, simulated annealing minus hill climbing, on jointly "
           "feasible held-out instances: number of instances and median difference in per-instance median $S/L$. "
           "Positive values favor hill climbing.")


def jonckheere(groups):
    """Jonckheere-Terpstra statistic: pairs ordered upward across the ordered groups, ties counted as half."""
    return sum(float((b[None, :] > a[:, None]).sum() + 0.5 * (b[None, :] == a[:, None]).sum())
               for i, a in enumerate(groups) for b in groups[i + 1:])


# Planned test of hypothesis 1: does annealing's penalty advantage over hill climbing grow with utilization?
trend_p = {}
for n in (20, 40, 60):
    advantage = [(-joint[(joint["n_courses"] == n) & (joint["u_target"] == u)]["diff"]).to_numpy()
                 for u in (0.4, 0.6, 0.8)]
    if min(len(a) for a in advantage) < 10:
        print(f"{n} courses: a cell has fewer than 10 jointly feasible instances; reported descriptively")
        continue
    rng = np.random.default_rng(188)
    pooled_values, cuts = np.concatenate(advantage), np.cumsum([len(a) for a in advantage])[:-1]
    permuted = np.array([jonckheere(np.split(rng.permutation(pooled_values), cuts)) for _ in range(10_000)])
    trend_p[n] = float(((permuted >= jonckheere(advantage)).sum() + 1) / (len(permuted) + 1))
    print(f"{n} courses: one-sided permutation p for a growing annealing advantage = {trend_p[n]:.4f}")

# %% compute
bad_start = stoch[stoch["greedy_H"] > 0]
rows = {}
for m in SEARCH:
    d, fixed = stoch[stoch["method"] == m], bad_start[bad_start["method"] == m]
    rows[NAMES[m]] = {"Evaluations per search": f"{d['evals'].mean():,.0f}",
                      "Repaired runs": f"{int(fixed['feasible'].sum())} of {len(fixed)}",
                      "Repaired (%)": pct(fixed["feasible"].mean()),
                      "Median time to feasible (s)": num(fixed["first_feasible_time"].median(), 2)}
table = pd.DataFrame(rows).T
table.index.name = "Method"
show_table(table, "compute", "Search effort and repair in the held-out runs: mean objective evaluations per "
           "one-second search, repairs of the 48 infeasible greedy starts (three runs each), and median CPU "
           "seconds to the first feasible timetable among successful repairs.")

greedy_time = test.groupby("n_courses")["greedy_time"].agg(["mean", "max"])
print("greedy construction CPU seconds on macOS by size:")
print(greedy_time.round(3))
left_over = test.loc[test["greedy_H"] > 0, "greedy_H"]
print(f"hard violations left by greedy on its {len(left_over)} infeasible held-out starts: median "
      f"{left_over.median():g}, maximum {left_over.max()}")

# The same held-out instances, seeds, settings, and one-second budget on a faster machine: the two prototype
# sessions archived in results/prototypes reran every method on macOS.
sessions = {"Main experiment (Windows)": stoch}
for label, file in (("Prototype session 1 (macOS)", "min_conflicts_then_hc_runs.csv"),
                    ("Prototype session 2 (macOS)", "sa_then_hc_first_version_runs.csv")):
    d = pd.read_csv(f"results/prototypes/{file}")
    sessions[label] = d[d["method"].isin(SEARCH)].assign(
        feasible=lambda x: x["H"] == 0, greedy_H=lambda x: x["instance"].map(test.set_index("instance")["greedy_H"]))
machines = {}
for label, d in sessions.items():
    hard = d[d["greedy_H"] > 0]
    assert hard.groupby("method").size().eq(len(bad_start) // len(SEARCH)).all()
    machines[label] = {"evaluations": d.groupby("method")["evals"].mean().round(-2).astype(int).to_dict(),
                       "repaired": hard.groupby("method")["feasible"].sum().astype(int).to_dict()}
    print(f"{label}: mean evaluations per run {machines[label]['evaluations']}; repaired runs of "
          f"{len(bad_start) // len(SEARCH)} {machines[label]['repaired']}")

fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.25), layout="constrained", width_ratios=[1.35, 1])
budget = runs["budget"].iloc[0]
times = np.linspace(0, budget, 65)
for m in SEARCH:
    color, _, line, _ = STYLE[m]
    first = stoch[stoch["method"] == m]["first_feasible_time"].fillna(np.inf).to_numpy()
    axes[0].plot(times, [100 * (first <= t).mean() for t in times], color=color, ls=line, lw=1.3, label=NAMES[m])
axes[0].axhline(100 * (test["greedy_H"] == 0).mean(), color=STYLE["Greedy"][0], ls=STYLE["Greedy"][2], lw=1,
                label="Greedy start")
axes[0].set(xlabel="CPU seconds after the greedy start", ylabel="Runs feasible so far (%)")
axes[0].grid(alpha=0.25)
axes[0].legend(loc="upper left")
parts = stoch[stoch["feasible"]].groupby("method")[["G", "U", "C"]].sum().loc[SEARCH]
share = 100 * parts.div(parts.sum(axis=1), axis=0)
bottom = np.zeros(len(share))
for part, color, hatch, label in zip("GUC", ["#56B4E9", "#E69F00", "#999999"], ["", "////", "...."],
                                     ["Idle periods ($G$)", "Undesirable periods ($U$)", "Extra rooms ($C$)"]):
    axes[1].bar(range(len(share)), share[part], bottom=bottom, color=color, hatch=hatch, edgecolor="black", lw=0.4,
                label=label, width=0.6)
    bottom += share[part].to_numpy()
axes[1].set_xticks(range(len(share)), ["Hill\nclimbing", "Simulated\nannealing", "Genetic\nalgorithm"])
axes[1].set(ylabel="Share of preference penalty (%)", ylim=(0, 100))
axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=1, frameon=False)
print("share of the preference penalty of feasible runs (%):")
print(share.round(1))
show_figure(fig, "search-performance", "Held-out runs. Left: share of runs that had reached feasibility by each "
            "CPU time. Right: composition of the preference penalty among feasible runs.")

# %% extension
ext_inst = pd.read_csv("results/extension_instances.csv")
ext_runs = pd.read_csv("results/extension_runs.csv")
with open("results/extension_meta.json") as f:
    ext_meta = json.load(f)
ext = load_runs(ext_inst, ext_runs)
EXT = ["HC", "SA", "GA", "SA-HC"]
BUDGETS = sorted(ext_runs["budget"].unique())
print("machine:", ext_meta["platform"], "| Python", ext_meta["python"], "| workers", ext_meta["workers"])

# Every saved timetable is rescored from scratch and must match the recorded scores.
recorded = ext_runs.set_index(["instance", "method", "seed", "budget"])
loaded = {i: Instance.load(f"data/instances/confirm/{i}.json") for i in ext_inst["instance"]}
rescored = set()
with gzip.open("results/extension_assignments.jsonl.gz", "rt") as f:
    for line in f:
        saved = json.loads(line)
        key = (saved["instance"], saved["method"], saved["seed"], saved["budget"])
        score = evaluate(loaded[saved["instance"]], saved["room"], saved["period"])
        assert key not in rescored and all(score[k] == recorded.loc[key, k] for k in ("H", "S", "G", "U", "C"))
        rescored.add(key)
assert rescored == set(recorded.index)
print(f"rescored {len(rescored)} saved timetables: all match the recorded scores")

greedy_ok = int((ext_inst["greedy_H"] == 0).sum())
bad = int((ext_inst["greedy_H"] > 0).sum())
rows = {"Greedy": {(f"{b:g} s", c): "—" for b in BUDGETS for c in ("Feasible (%)", "Repaired runs", "Evaluations")}}
for b in BUDGETS:
    rows["Greedy"][(f"{b:g} s", "Feasible (%)")] = pct(greedy_ok / len(ext_inst))
for m in EXT:
    rows[NAMES[m]] = {}
    for b in BUDGETS:
        d = ext[(ext["method"] == m) & (ext["budget"] == b)]
        fixed = d[d["greedy_H"] > 0]
        rows[NAMES[m]][(f"{b:g} s", "Feasible (%)")] = pct(d["feasible"].mean())
        rows[NAMES[m]][(f"{b:g} s", "Repaired runs")] = f"{int(fixed['feasible'].sum())} of {len(fixed)}"
        rows[NAMES[m]][(f"{b:g} s", "Evaluations")] = f"{d['evals'].mean():,.0f}"
table = pd.DataFrame(rows).T
table.columns = pd.MultiIndex.from_tuples(table.columns)
table.index.name = "Method"
show_table(table, "extension-feasibility", f"Follow-up experiment on {len(ext_inst)} follow-up instances, every "
           f"method on one macOS machine: feasibility rate, repairs of the {bad} infeasible greedy starts (three "
           "runs each), and mean objective evaluations per run at each search budget. Greedy is not a search, so "
           "its other cells are empty.")

# The plan specified the three two-stage contrasts at one second and descriptive repeats at five seconds.
rng = np.random.default_rng(188)
ext_by_inst = {b: ext[ext["budget"] == b].pivot_table(index=["n_courses", "u_target", "instance"], columns="method",
                                                      values="feasible", aggfunc="mean")[EXT] for b in BUDGETS}
quick_by_inst, slow_by_inst = ext_by_inst[BUDGETS[0]], ext_by_inst[BUDGETS[-1]]
boot = stratified_bootstrap(quick_by_inst, rng)
GAPS = [("SA-HC", "HC", "primary"), ("SA-HC", "SA", "secondary"), ("SA-HC", "GA", "secondary"),
        ("SA", "HC", "post hoc"), ("GA", "HC", "post hoc")]
SHORT = {"HC": "hill climbing", "SA": "annealing", "GA": "genetic algorithm", "SA-HC": "two-stage"}
gaps, gap_rows = {}, {}
for first, second, note in GAPS:
    low, high = np.percentile(100 * (boot[first] - boot[second]), [2.5, 97.5])
    gaps[first, second] = {"quick": 100 * (quick_by_inst[first] - quick_by_inst[second]).mean(), "low": low,
                           "high": high, "slow": 100 * (slow_by_inst[first] - slow_by_inst[second]).mean(),
                           "first_more": int((quick_by_inst[first] > quick_by_inst[second]).sum()),
                           "second_more": int((quick_by_inst[first] < quick_by_inst[second]).sum())}
    g = gaps[first, second]
    gap_rows[f"{SHORT[first].capitalize()} − {SHORT[second]} ({note})"] = {
        "1 s": num(g["quick"], 1), "95% interval": f"{num(g['low'], 1)} to {num(g['high'], 1)}",
        "Instances": f"{g['first_more']} / {g['second_more']}", "5 s": num(g["slow"], 1)}
table = pd.DataFrame(gap_rows).T
table.index.name = "Comparison (first − second)"
show_table(table, "extension-gaps", "Differences in follow-up feasibility rates in percentage points. The first "
           "three comparisons at one second were planned (one primary and two secondary). The last two were "
           "post hoc. The unadjusted 95% bootstrap intervals resample paired instances within size and utilization "
           f"strata. Counts show how many of the {len(ext_inst)} instances favored the first or second method "
           "in number of feasible one-second runs. Five-second differences are descriptive.")
primary_sign = binomtest(gaps["SA-HC", "HC"]["first_more"],
                         gaps["SA-HC", "HC"]["first_more"] + gaps["SA-HC", "HC"]["second_more"]).pvalue
print("Post hoc, unadjusted two-sided exact sign test for the planned primary contrast at 1 s "
      f"(two-stage vs hill climbing, excluding tied instances) gives p = {primary_sign:.4f}")

# Penalties. On a feasible greedy start the two-stage search is hill climbing by construction, so the
# planned comparison is on instances whose greedy start was infeasible and that every method repaired.
def feasible_medians(frame, methods):
    """Per-instance median S/L for each method, missing if any seed was infeasible."""
    columns = {}
    for m in methods:
        d = per_instance(frame, m)
        columns[m] = d["SL"].where(d["all_feasible"])
    return pd.DataFrame(columns)


rows, common_means, common_counts, ext_hard = {}, {}, {}, {}
for b in BUDGETS:
    at_budget = ext[(ext["budget"] == b) & (ext["method"] != "Greedy")]
    easy, ext_hard[b] = at_budget[at_budget["greedy_H"] == 0], at_budget[at_budget["greedy_H"] > 0]
    common = feasible_medians(ext_hard[b], EXT).dropna()
    common_means[b], common_counts[b] = common.mean(), len(common)
    for m in EXT:
        rows.setdefault(NAMES[m], {}).update({
            (f"{b:g} s", "Feasible start"): num(easy[easy["method"] == m]["SL"].mean()),
            (f"{b:g} s", "Repaired by all"): num(common[m].mean())})
table = pd.DataFrame(rows).T
table.columns = pd.MultiIndex.from_tuples(table.columns)
table.index.name = "Method"
show_table(table, "extension-penalty", f"On the {greedy_ok} feasible greedy starts, the two-stage search begins "
           "with hill climbing and the table reports mean penalty per meeting ($S/L$) across runs. The planned "
           "secondary analysis averages per-instance medians across initially infeasible follow-up instances "
           f"that all four methods repaired with all three seeds ({common_counts[BUDGETS[0]]} of {bad} at "
           f"{BUDGETS[0]:g} s and {common_counts[BUDGETS[-1]]} of {bad} in the descriptive repeat at "
           f"{BUDGETS[-1]:g} s).")


def penalty_pair(frame, first, second):
    """Median penalties of two methods on the instances both made feasible in every run."""
    x, y = per_instance(frame, first), per_instance(frame, second)
    both = x["all_feasible"] & y["all_feasible"]
    diff = (x.loc[both, "S"] - y.loc[both, "S"]) / x.loc[both, "L"]
    return {"instances": int(both.sum()), "first_lower": int((diff < 0).sum()), "ties": int((diff == 0).sum()),
            "second_lower": int((diff > 0).sum()), "first_mean": x.loc[both, "SL"].mean(),
            "second_mean": y.loc[both, "SL"].mean(), "mean_diff": diff.mean(),
            "wilcoxon": wilcoxon(diff, zero_method="pratt").pvalue}


# Post hoc: the two-stage search against each one-stage method, on the infeasible starts that the two
# methods of a pair both repaired in every run. A pair needs no third method to succeed, so it keeps more
# instances than the four-method subset above.
pair_stats, pair_rows = {}, {}
for other in ("HC", "SA", "GA"):
    for b in BUDGETS:
        pair_stats[other, b] = g = penalty_pair(ext_hard[b], "SA-HC", other)
        pair_rows[f"{SHORT[other].capitalize()}, {b:g} s"] = {
            "Instances": f"{g['instances']}", "Two-stage lower": f"{g['first_lower']}",
            "Two-stage higher": f"{g['second_lower']}", "Two-stage $S/L$": num(g["first_mean"]),
            "Other $S/L$": num(g["second_mean"]), "Wilcoxon $p$": pvalue(g["wilcoxon"])}
table = pd.DataFrame(pair_rows).T
table.index.name = "Other method, budget"
show_table(table, "extension-pairs", f"Post hoc comparisons among the {bad} initially infeasible follow-up "
           "instances. Each row includes the instances that both methods repaired with all three seeds. Counts "
           "compare the per-instance medians of $S/L$, and the penalty columns average those medians. Two-sided "
           "Wilcoxon signed-rank $p$-values are unadjusted.")
print("greedy-feasible follow-up instances by target utilization:",
      ext_inst.groupby("u_target")["greedy_H"].agg(lambda h: int((h == 0).sum())).to_dict(), "of 45 each")

fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.3), layout="constrained", width_ratios=[1.25, 1])
long = ext[ext["budget"] == BUDGETS[-1]]
times = np.linspace(0, BUDGETS[-1], 201)
for m in EXT:
    color, _, line, _ = STYLE[m]
    first = long[long["method"] == m]["first_feasible_time"].fillna(np.inf).to_numpy()
    axes[0].plot(times, [100 * (first <= t).mean() for t in times], color=color, lw=1.3, ls=line, label=NAMES[m])
axes[0].axhline(100 * greedy_ok / len(ext_inst), color=STYLE["Greedy"][0], ls=STYLE["Greedy"][2], lw=1,
                label="Greedy start")
axes[0].set(xlabel=f"CPU seconds after the greedy start ({BUDGETS[-1]:g} s runs)", ylabel="Runs feasible so far (%)")
axes[0].grid(alpha=0.25)
axes[0].legend(loc="center right")
# Group methods by budget. The two samples differ in which instances all methods repaired.
ax = axes[1]
x = np.array([0, 1, 2, 3.25])
offsets = np.arange(len(BUDGETS)) * 5.3
for offset, b in zip(offsets, BUDGETS):
    for pos, m in zip(x + offset, EXT):
        ax.bar(pos, common_means[b][m], width=0.8, color=STYLE[m][0],
               hatch=STYLE[m][3][:2], edgecolor="black", lw=0.4, alpha=0.8)
    ax.annotate(f"{b:g} s ({common_counts[b]} instances)", (x.mean() + offset, 0),
                xycoords=ax.get_xaxis_transform(), xytext=(0, -18),
                textcoords="offset points", ha="center", va="top")
ax.set_xticks(np.concatenate([x + offset for offset in offsets]), ["HC", "SA", "GA", "SA→HC"] * len(BUDGETS))
ax.set(ylabel="Mean of instance medians ($S/L$)", ylim=(0, 0.8))
show_figure(fig, "extension", "Follow-up experiment. The left panel shows the percentage of five-second runs "
            "that had reached feasibility by each CPU time. The right panel compares methods within each budget "
            "on initially infeasible instances that all four repaired in every run. Bars show the mean of the "
            "per-instance median penalties per meeting. The two budgets cover different sets of instances "
            "(HC hill climbing, SA simulated annealing, GA genetic algorithm, SA→HC two-stage search).")

# %% sensitivity
# Post hoc sensitivity check (scripts/run_sensitivity.py). The selected annealing setting was chosen for
# feasibility and rarely improves penalties, so the follow-up instances were rerun with a cooler setting from
# the tuning grid (target acceptance 0.2, temperature ratio 0.01) for annealing ("SA-cool") and for the
# two-stage search ("SA-HC-cool"). The selected annealing setting was repeated in the same session
# ("SA-repeat") to show how much a rerun alone moves the numbers.
sens_runs = pd.read_csv("results/sensitivity_runs.csv")
recorded = sens_runs.set_index(["instance", "method", "seed", "budget"])
rescored = set()
with gzip.open("results/sensitivity_assignments.jsonl.gz", "rt") as f:
    for line in f:
        saved = json.loads(line)
        key = (saved["instance"], saved["method"], saved["seed"], saved["budget"])
        score = evaluate(loaded[saved["instance"]], saved["room"], saved["period"])
        assert key not in rescored and all(score[k] == recorded.loc[key, k] for k in ("H", "S", "G", "U", "C"))
        rescored.add(key)
assert rescored == set(recorded.index) and len(rescored) == 3 * 3 * len(ext_inst) * len(BUDGETS)
print(f"rescored {len(rescored)} saved timetables: all match the recorded scores")
print("settings:", {m: d["params"].iloc[0] for m, d in sens_runs.groupby("method")})

SENS = {"SA": "Warm SA", "SA-HC": "Warm two-stage", "SA-repeat": "Warm SA repeat", "SA-cool": "Cool SA",
        "SA-HC-cool": "Cool two-stage"}
sens = load_runs(ext_inst, pd.concat([ext_runs[ext_runs["method"].isin(["HC", "SA", "SA-HC"])], sens_runs],
                                     ignore_index=True))
sens = sens[sens["method"] != "Greedy"]
expected = pd.MultiIndex.from_product([BUDGETS, ["HC", *SENS], ext_inst["instance"], [0, 1, 2]])
observed = sens.set_index(["budget", "method", "instance", "seed"]).index
assert observed.is_unique and observed.sort_values().equals(expected.sort_values())
assert sens["L"].eq(sens["instance"].map(ext_inst.set_index("instance")["L"])).all()
session = {m: "original" if m in EXT else "later" for m in ["HC", *SENS]}


def comparison_label(first, second):
    batch = f"{session[first]} session" if session[first] == session[second] else "cross-session"
    return f"{first} minus {second} ({batch})"


rows, sens_hard, sens_start_ok, sens_medians, sens_common = {}, {}, {}, {}, {}
sens_feasible, sens_repaired, sens_gaps = {}, {}, {}
print("Post hoc feasibility contrasts with unadjusted 95% bootstrap intervals from 10,000 paired resamples "
      "of instances within size and utilization strata")
for b in BUDGETS:
    at_budget = sens[sens["budget"] == b]
    sens_start_ok[b], sens_hard[b] = at_budget[at_budget["greedy_H"] == 0], at_budget[at_budget["greedy_H"] > 0]
    sens_medians[b] = feasible_medians(sens_hard[b], SENS)
    sens_common[b] = sens_medians[b].dropna()
    sens_repaired[b] = sens_hard[b].groupby("method")["feasible"].sum()
    for m in ["HC"] + list(SENS):
        d = at_budget[at_budget["method"] == m]
        sens_feasible[m, b] = int(d["feasible"].sum())
        label = f"{SENS.get(m, NAMES['HC'])} ({session[m]})"
        rows.setdefault(label, {}).update({
            (f"{b:g} s", "Feasible"): f"{sens_feasible[m, b]}",
            (f"{b:g} s", "Start"): num(sens_start_ok[b][sens_start_ok[b]["method"] == m]["SL"].mean()),
            (f"{b:g} s", "Repaired"): num(sens_common[b][m].mean()) if m in SENS else "—"})
    by_inst = at_budget.pivot_table(index=["n_courses", "u_target", "instance"], columns="method", values="feasible",
                                    aggfunc="mean")
    boot = stratified_bootstrap(by_inst, np.random.default_rng(188))
    for first, second in (("SA-repeat", "SA-cool"), ("SA-HC", "SA-cool"), ("SA-cool", "HC")):
        low, high = np.percentile(100 * (boot[first] - boot[second]), [2.5, 97.5])
        sens_gaps[first, second, b] = (100 * (by_inst[first] - by_inst[second]).mean(), low, high)
        print(f"{b:g} s, {comparison_label(first, second)}, "
              f"{sens_feasible[first, b]} vs {sens_feasible[second, b]} feasible of {3 * len(ext_inst)} runs each "
              f"({sens_repaired[b][first]} vs {sens_repaired[b][second]} repairs of {3 * bad} runs each), "
              f"overall gap {sens_gaps[first, second, b][0]:+.4f} percentage points "
              f"(95% interval {low:.4f} to {high:.4f})")
table = pd.DataFrame(rows).T
table.columns = pd.MultiIndex.from_tuples(table.columns)
table.index.name = "Method (session)"
show_table(table, "sensitivity", "Post hoc comparison of the selected warm setting (target acceptance 0.8, "
           "temperature ratio 0.1) and the cool setting (0.2 and 0.01). The warm simulated annealing (SA) repeat "
           f"and cool SA share the later session. Feasible counts runs out of {3 * len(ext_inst)} per method "
           f"and budget. Start averages $S/L$ over {3 * greedy_ok} runs from {greedy_ok} feasible starts. "
           "Repaired averages per-instance medians of $S/L$ where all five annealing variants, including the "
           f"repeat, repaired all three seeds ({len(sens_common[BUDGETS[0]])} of {bad} initially infeasible "
           f"instances at {BUDGETS[0]:g} s and {len(sens_common[BUDGETS[-1]])} of {bad} at {BUDGETS[-1]:g} s).")

# Use one intersection for both switching contrasts. The warm repeat is only a temperature control.
switch_methods = ["SA", "SA-HC", "SA-cool", "SA-HC-cool"]
switch_medians = sens_medians[5.0][switch_methods]
switch_ids = switch_medians.dropna().index
switch_frame = sens_hard[5.0][sens_hard[5.0]["instance"].isin(switch_ids)]
draws = np.random.default_rng(188).integers(len(switch_ids), size=(10_000, len(switch_ids)))
switch_stats, rows = {}, {}
for setting, plain, switched in [("Warm", "SA", "SA-HC"), ("Cool", "SA-cool", "SA-HC-cool")]:
    switch_stats[setting] = g = penalty_pair(switch_frame, switched, plain)
    differences = (switch_medians.loc[switch_ids, switched] - switch_medians.loc[switch_ids, plain]).to_numpy()
    estimate = interval(setting, g["mean_diff"], differences[draws].mean(axis=1), 4)
    g["interval"] = estimate["95% interval"]
    rows[f"{setting} ({session[plain]})"] = {
        "Continued": num(g["second_mean"], 4),
        "Switched": num(g["first_mean"], 4),
        "Difference": estimate["Estimate"],
        "95% interval": g["interval"],
        "Lower / tied / higher": f"{g['first_lower']} / {g['ties']} / {g['second_lower']}"}
table = pd.DataFrame(rows).T
table.index.name = "Setting (session)"
show_table(table, "switching", "Post hoc five-second penalties for continued annealing and switching to hill "
           f"climbing. Both rows use the same {len(switch_ids)} of {bad} initially infeasible instances "
           "repaired in all three runs by all four variants shown. Each penalty is the mean of the instance "
           "medians of $S/L$. Differences (switched minus continued) use unrounded medians. Unadjusted 95% "
           f"percentile intervals resample the {len(switch_ids)} instances together 10,000 times, keeping "
           "the four variants paired. Counts show how often the switched median was lower, tied, or higher.")

sens_pairs = {}
print("Post hoc paired penalties where both methods were feasible with all three seeds. Means and counts "
      "compare per-instance medians of S/L. Two-sided Wilcoxon p-values are unadjusted.")
for b in BUDGETS:
    groups = {"infeasible starts": sens_hard[b], "feasible starts": sens_start_ok[b], "all starts": sens[sens["budget"] == b]}
    comparisons = [("SA-repeat", "SA-cool", "infeasible starts"), ("SA-cool", "SA-HC", "infeasible starts"),
                   ("SA-cool", "HC", "infeasible starts"), ("SA-HC-cool", "SA-cool", "infeasible starts"),
                   ("SA-repeat", "SA", "infeasible starts"), ("SA-cool", "HC", "feasible starts")]
    if b == 1.0:
        comparisons += [("SA-cool", "SA-HC", "feasible starts"), ("SA-cool", "SA-HC", "all starts")]
    for first, second, group in comparisons:
        frame = groups[group]
        sens_pairs[first, second, b, group] = g = penalty_pair(frame, first, second)
        print(f"{b:g} s, {comparison_label(first, second)}, {g['instances']} of {frame['instance'].nunique()} "
              f"{group}, means {g['first_mean']:.4f} vs {g['second_mean']:.4f}, difference {g['mean_diff']:+.4f}, "
              f"{first} lower/tied/higher {g['first_lower']}/{g['ties']}/{g['second_lower']}, p = {g['wilcoxon']:.4g}")
sens_evals = sens.groupby(["budget", "method"])["evals"].mean()
for batch in ("original", "later"):
    methods = [m for m in session if session[m] == batch]
    print(f"Mean evaluations per one-second run ({batch} session)", sens_evals[BUDGETS[0]][methods].round(-2).astype(int).to_dict())
improved_by_setting = (frames["SA"][frames["SA"]["feasible_start"]].assign(better=lambda d: ~d["unchanged"])
                       .groupby(["accept_rate", "final_ratio"])["better"].sum())
print("development feasible-start runs (of 63) that improved the greedy penalty, by annealing setting:")
print(improved_by_setting.unstack())

# %% cohorts
def cohort_burden(instance, period):
    """Idle periods per week and first- or last-period meetings per week, for each cohort."""
    idle, edge = [], []
    for courses in instance.cohort_courses:
        periods = [period[m] for c in courses for m in instance.course_meeting_ids[c]]
        gaps = 0
        for day in range(DAYS):
            slots = sorted({p % PERIODS_PER_DAY for p in periods if p // PERIODS_PER_DAY == day})
            if slots:
                gaps += slots[-1] - slots[0] + 1 - len(slots)
        idle.append(gaps)
        edge.append(sum(p in instance.undesirable_set for p in periods))
    return np.array(idle), np.array(edge)


def burden_row(instance, period):
    idle, edge = cohort_burden(instance, period)
    return {"idle_mean": idle.mean() / DAYS, "idle_worst": idle.max() / DAYS,
            "edge_mean": edge.mean(), "edge_worst": edge.max()}


# The 87 follow-up instances with a feasible greedy start, where every run of every method is feasible.
easy_ids = ext_inst.loc[ext_inst["greedy_H"] == 0, "instance"]
example_instance = "confirm_n20_u0.4_0"
example_seed = 1
example_cohort = 4  # Fifth cohort in the instance's stored order.
start_rows = {}
weekly_loads = {}
for name in easy_ids:
    greedy_start = json.loads(Path(f"data/instances/confirm/{name}.greedy.json").read_text())
    problem = loaded[name]
    start_rows[name] = burden_row(problem, greedy_start["period"])
    weekly_loads[name] = [sum(problem.course_meetings[c] for c in courses) for courses in problem.cohort_courses]
    if name == example_instance:
        example_before = cohort_burden(problem, greedy_start["period"])[1][example_cohort]
mean_load = np.mean([np.mean(loads) for loads in weekly_loads.values()])
max_load = np.mean([max(loads) for loads in weekly_loads.values()])
starts = pd.DataFrame(start_rows).T
searched = []
with gzip.open("results/extension_assignments.jsonl.gz", "rt") as f:
    for line in f:
        saved = json.loads(line)
        if saved["budget"] == BUDGETS[0] and saved["instance"] in start_rows:
            if (saved["instance"], saved["method"], saved["seed"]) == (example_instance, "HC", example_seed):
                example_after = cohort_burden(loaded[example_instance], saved["period"])[1][example_cohort]
            searched.append({"instance": saved["instance"], "method": saved["method"], "seed": saved["seed"],
                             **burden_row(loaded[saved["instance"]], saved["period"])})
searched = pd.DataFrame(searched).merge(
    ext_runs[ext_runs["budget"] == BUDGETS[0]][["instance", "method", "seed", "S", "G", "U"]],
    on=["instance", "method", "seed"])
assert np.allclose(searched["idle_mean"] * DAYS * searched["instance"].map(lambda n: loaded[n].K), searched["G"])

measures = ["idle_mean", "idle_worst", "edge_mean", "edge_worst"]
by_method = searched.groupby(["method", "instance"])[measures].median().groupby("method").mean()
by_method.loc["Greedy"] = starts[measures].astype(float).mean()
table = by_method.loc[["Greedy"] + EXT].map(lambda v: num(v, 2))
table.columns = pd.MultiIndex.from_tuples(
    [("Idle periods per day", "Mean cohort"), ("Idle periods per day", "Worst cohort"),
     ("Undesirable-period meetings per week", "Mean cohort"), ("Undesirable-period meetings per week", "Worst cohort")])
table.index = pd.Index([NAMES[m] for m in ["Greedy"] + EXT], name="Method")
show_table(table, "cohorts", f"Cohort burden at one second on the {len(starts)} follow-up instances with a feasible "
           "greedy start: idle periods per day and weekly meetings in an undesirable (first or last) period, for "
           "the mean cohort and for the worst-off cohort, which can differ between the two measures (median over "
           f"seeds, mean over instances). Weekly meeting loads averaged {mean_load:.1f} per cohort and {max_load:.1f} "
           "for the busiest cohort.")

start_s = ext_inst.set_index("instance")["greedy_S"]
searched["lower_total"] = searched["S"] < searched["instance"].map(start_s)
searched["worst_cohort_worse"] = ((searched["idle_worst"] > searched["instance"].map(starts["idle_worst"]))
                                  | (searched["edge_worst"] > searched["instance"].map(starts["edge_worst"])))
traded = searched[searched["lower_total"] & searched["worst_cohort_worse"]]
trade_example = searched[(searched["instance"] == example_instance) & (searched["method"] == "HC")
                         & (searched["seed"] == example_seed)].iloc[0]
print(f"{traded['instance'].nunique()} of {len(starts)} instances have a run with a lower total penalty but a heavier "
      "worst-cohort burden")
print(f"example {trade_example['instance']}, hill climbing, seed 1: total penalty {int(start_s[trade_example['instance']])} -> "
      f"{int(trade_example['S'])}; worst cohort's undesirable-period meetings per week "
      f"{int(starts.loc[trade_example['instance'], 'edge_worst'])} -> {int(trade_example['edge_worst'])}")

# %% checks
# The numerical claims in the text are recomputed here, so the prose cannot drift from the archived results.
def same(value, quoted, digits):
    assert round(float(value), digits) == quoted, (value, quoted)


feasible_runs = allr.groupby("method")["feasible"].sum()
assert [int(feasible_runs[m]) for m in METHODS] == [87, 312, 326, 335] and len(test) == 135
assert baseline == 63 and int((dev["greedy_H"] == 0).sum()) == 21 and len(dev) == 27
sa_grid, ga_grid = grids["SA"].to_numpy(), grids["GA"].to_numpy()
assert (sa_grid.min() - 63, sa_grid.max() - 63) == (1, 4) and int((sa_grid == 66).sum()) == 5
assert sa_grid.max() == 67 and ga_grid.max() == 70 and (ga_grid[1:] == 63).all()
assert tuning_rows[0]["Greedy penalty retained"] == "56 of 63"
assert chosen == {"SA": {"accept_rate": 0.8, "final_ratio": 0.1}, "GA": {"pop_size": 10, "mutation_strength": 1}}
assert ga_grid.max() - 63 == 7
for a, b, quoted in [("GA", "HC", 5.7), ("GA", "SA", 2.2), ("SA", "HC", 3.5)]:
    same(100 * (by_instance[a] - by_instance[b]).mean(), quoted, 1)
ok_start = stoch[stoch["greedy_H"] == 0]
greedy_ok = test[test["greedy_H"] == 0]
same((greedy_ok["greedy_S"] / greedy_ok["L"]).mean(), 0.478, 3)
for m, quoted in [("SA", 0.473), ("GA", 0.462), ("HC", 0.420)]:
    same(ok_start[ok_start["method"] == m]["SL"].mean(), quoted, 3)
assert (improved["HC"], improved["GA"], improved["SA"]) == (85, 29, 13)
kept = unchanged.groupby("method")["same"].sum()
assert (int(kept["SA"]), int(kept["GA"]), int(kept["HC"]), len(ok_start) // 3) == (217, 168, 20, 261)
fixed_runs = stoch[(stoch["greedy_H"] > 0) & stoch["feasible"]]
assert fixed_runs.groupby("method").size().to_dict() == {"GA": 74, "HC": 51, "SA": 65}
same(fixed_runs[fixed_runs["method"] == "SA"]["SL"].mean(), 0.772, 3)
assert int((test["greedy_H"] > 0).sum()) == 48 and len(bad_start) == 3 * 144
assert (pairs.loc["SA − GA", ["joint", "a_lower", "ties", "b_lower"]].astype(int).tolist() == [96, 3, 61, 32])
same(pairs.loc["SA − GA", "mean"], 0.0205, 4)
assert pairs.loc["SA − GA", "wilcoxon"] < 0.0001 and (len(tied), ties_at_start, six_unchanged) == (61, 55, 28)
assert pairs.loc["SA − HC", ["joint", "b_lower"]].astype(int).tolist() == [95, 93]
assert pairs.loc["GA − HC", ["joint", "b_lower", "only_a", "only_b"]].astype(int).tolist() == [97, 91, 10, 2]
same(pairs.loc["GA − HC", "holm"], 0.1157, 4)
same(pairs.loc["GA − HC", "mcnemar"], 0.0386, 4)
h1 = joint.groupby(["n_courses", "u_target"])["diff"].agg(["size", "median"])
assert (h1["median"] > 0).all() and int((h1["size"] < 10).sum()) == 3
same(h1["median"].min(), 0.007, 3)
same(h1["median"].max(), 0.186, 3)
assert h1.loc[20, "median"].is_monotonic_increasing and h1.loc[40, "median"].is_monotonic_increasing
first = bad_start[bad_start["feasible"]].groupby("method")["first_feasible_time"].median()
assert [round(first[m], 2) for m in ("SA", "HC", "GA")] == [0.38, 0.42, 0.57]
assert int(((bad_start["first_feasible_time"] == 0)).sum()) == 3
assert all(abs(64 * t - round(64 * t)) < 1e-9 for trace in runs["trace"] for t, _, _ in json.loads(trace))
evaluations = stoch.groupby("method")["evals"].mean()
assert 8000 <= evaluations.min() and evaluations.max() <= 9500
assert (left_over.median(), left_over.max()) == (1, 5)
so_far = {m: [(stoch[stoch["method"] == m]["first_feasible_time"].fillna(np.inf) <= t).mean() for t in (0.25, 0.5, 0.75, 1.0)]
          for m in SEARCH}
assert all(so_far["SA"][k] > max(so_far["GA"][k], so_far["HC"][k]) for k in range(3)) and so_far["GA"][3] > so_far["SA"][3]
idle_and_undesirable = share["G"] + share["U"]
assert (round(idle_and_undesirable.min()), round(idle_and_undesirable.max())) == (87, 90)
first_session, second_session = machines["Prototype session 1 (macOS)"], machines["Prototype session 2 (macOS)"]
assert first_session["repaired"] == {"GA": 125, "HC": 98, "SA": 126}
assert second_session["repaired"] == {"GA": 116, "HC": 92, "SA": 108}
assert machines["Main experiment (Windows)"]["repaired"] == {"GA": 74, "HC": 51, "SA": 65}
assert all(45500 <= v <= 46000 for v in first_session["evaluations"].values())
assert all(34500 <= v <= 35000 for v in second_session["evaluations"].values())
dropped = pd.read_csv("results/prototypes/min_conflicts_then_hc_runs.csv")
dropped = dropped[dropped["instance"].isin(test.loc[test["greedy_H"] > 0, "instance"]) & (dropped["H"] == 0)]
assert dropped.groupby("method").size()[["HYB", "HC"]].tolist() == [57, 98]
same(test["greedy_time"].max(), 0.159, 3)
assert [round(v, 3) for v in greedy_time["mean"]] == [0.013, 0.051, 0.130]
overall = allr.groupby("method")["feasible"].mean()
same(100 * (overall["HC"] - overall["Greedy"]), 12.6, 1)
same(100 * (overall["GA"] - overall["Greedy"]), 18.3, 1)
by_u = test.groupby("u_target")["greedy_H"].agg(lambda h: int((h == 0).sum()))
assert [int(by_u[u]) for u in (0.4, 0.6, 0.8)] == [35, 31, 21] and (round(100 * 35 / 45), round(100 * 21 / 45)) == (78, 47)
quoted_intervals = {"GA − SA feasibility (percentage points)": ("2.2", "−1.5 to 5.9"),
                    "GA − HC feasibility (percentage points)": ("5.7", "2.5 to 9.1"),
                    "SA − HC feasibility (percentage points)": ("3.5", "−0.2 to 7.2"),
                    "SA − GA penalty per meeting ($S/L$), 96 jointly feasible instances": ("0.0205", "0.0106 to 0.0334")}
quoted_rows = {row["Measure"]: (row["Estimate"], row["95% interval"]) for row in summary}
assert all(quoted_rows[measure] == quoted for measure, quoted in quoted_intervals.items())
by_method_u = allr.pivot_table(index="method", columns="u_target", values="feasible", aggfunc="sum")
assert (by_method_u.loc["SA"] - by_method_u.loc["HC"]).astype(int).tolist() == [4, 3, 7]
assert (by_method_u.loc[METHODS].diff(axis=1).iloc[:, 1:] <= 0).all().all()
assert list(trend_p) == [20] and round(trend_p[20], 4) == 0.9996
assert pooled == {0.4: 63.0, 0.6: 102.0, 0.8: 140.5}
big = test[test["n_courses"] == 60]
assert (big["L"].min(), big["L"].max(), big["R"].min(), big["R"].max()) == (132, 147, 6, 12)
assert 132 * np.log10(30 * 6) > 297

# follow-up experiment
quick, slow = (ext[(ext["budget"] == b) & (ext["method"] != "Greedy")] for b in BUDGETS)
assert BUDGETS == [1.0, 5.0] and len(ext_inst) == 135 and int((ext_inst["greedy_H"] == 0).sum()) == 87
assert quick.groupby("method")["feasible"].sum().to_dict() == {"GA": 385, "HC": 368, "SA": 386, "SA-HC": 387}
repairs = {b: d[d["greedy_H"] > 0].groupby("method")["feasible"].sum().to_dict() for b, d in zip(BUDGETS, (quick, slow))}
assert repairs[1.0] == {"GA": 124, "HC": 107, "SA": 125, "SA-HC": 126}
assert repairs[5.0] == {"GA": 140, "HC": 120, "SA": 144, "SA-HC": 144}
quoted_gaps = {("SA-HC", "HC"): (4.7, 1.5, 8.1, 17, 7), ("SA-HC", "SA"): (0.2, -0.5, 1.0, 2, 1),
               ("SA-HC", "GA"): (0.5, -1.7, 3.0, 8, 7), ("SA", "HC"): (4.4, 1.5, 7.7, 17, 7),
               ("GA", "HC"): (4.2, 1.2, 7.2, 17, 3)}
for pair, quoted in quoted_gaps.items():
    g = gaps[pair]
    assert (round(g["quick"], 1), round(g["low"], 1), round(g["high"], 1), g["first_more"], g["second_more"]) == quoted
same(primary_sign, 0.0639, 4)
outcomes = quick.pivot_table(index=["instance", "seed"], columns="method", values="feasible", aggfunc="first")
assert int((outcomes["SA"] != outcomes["SA-HC"]).sum()) == 3
quick_by_u = quick.pivot_table(index="method", columns="u_target", values="feasible", aggfunc="sum").astype(int)
assert quick_by_u.loc["HC"].tolist() == [115, 123, 130]
assert (quick_by_u.loc["SA"] - quick_by_u.loc["HC"]).tolist() == [16, 2, 0]
assert 48000 <= quick.groupby("method")["evals"].mean().min() and quick.groupby("method")["evals"].mean().max() <= 50000
easy_quick = quick[quick["greedy_H"] == 0].groupby("method")["SL"].mean()
assert [round(easy_quick[m], 3) for m in ("SA-HC", "HC", "SA")] == [0.345, 0.346, 0.467]
assert common_counts == {1.0: 19, 5.0: 34}
by_u = ext_inst.groupby("u_target")["greedy_H"].agg(lambda h: int((h == 0).sum()))
assert [int(by_u[u]) for u in (0.4, 0.6, 0.8)] == [29, 31, 27]
quoted_pairs = {("SA", 1.0): (34, 33, 0), ("SA", 5.0): (48, 47, 1), ("GA", 1.0): (31, 23, 7), ("GA", 5.0): (46, 43, 3),
                ("HC", 1.0): (22, 3, 15), ("HC", 5.0): (34, 19, 9)}
assert all((pair_stats[k]["instances"], pair_stats[k]["first_lower"], pair_stats[k]["second_lower"]) == v
           for k, v in quoted_pairs.items())
assert [round(pair_stats["HC", b][k], 3) for b in BUDGETS for k in ("first_mean", "second_mean")] == [0.450, 0.399, 0.339, 0.351]
assert round(pair_stats["HC", 5.0]["wilcoxon"], 3) == 0.077
repair_gaps = [abs(d["repaired"]["SA"] - d["repaired"]["GA"]) for d in machines.values()]
repair_gaps += [abs(repairs[b]["SA"] - repairs[b]["GA"]) for b in BUDGETS]
assert first_session["repaired"]["SA"] - second_session["repaired"]["SA"] == 18 and max(repair_gaps) == 9
assert not set(ext_inst["seed"]) & set(inst["seed"])
dev_bad = int((dev["greedy_H"] > 0).sum())
assert dev_bad == 6
assert [round(common_means[1.0][m], 3) for m in ("SA-HC", "SA", "GA", "HC")] == [0.420, 0.667, 0.507, 0.390]
assert [round(common_means[5.0][m], 3) for m in ("SA-HC", "HC", "GA", "SA")] == [0.339, 0.351, 0.449, 0.622]
assert tuning_compare == {"selected": {"feasible": 67, "improved": 7, "feasible_starts": 63},
                          "cooler": {"feasible": 66, "improved": 45, "feasible_starts": 63}}
assert len(acceptance) == 81 and (acceptance["accept_rate_hard"] == 0).all()
assert set(zip(acceptance["instance"], acceptance["seed"])) == {(i, seed) for i in dev["instance"] for seed in (0, 1, 2)}
assert acceptance["accept_rate_soft"].notna().all()
assert round(100 * acceptance["accept_rate_soft"].median(), 1) == 49.8
assert (round(pair_stats["SA", 5.0]["first_mean"], 3), round(pair_stats["SA", 5.0]["second_mean"], 3)) == (0.342, 0.649)
assert (traded["instance"].nunique(), len(starts), len(searched)) == (24, 87, 87 * 4 * 3)
assert (int(start_s[trade_example["instance"]]), int(trade_example["S"])) == (9, 6)
assert (weekly_loads[example_instance][example_cohort], example_before, example_after) == (12, 2, 3)
assert (round(mean_load, 1), round(max_load, 1)) == (15.5, 20.3)
assert (int(starts.loc[trade_example["instance"], "edge_worst"]), int(trade_example["edge_worst"])) == (2, 3)
assert [round(by_method.loc[m, "idle_worst"], 2) for m in ("HC", "SA-HC")] == [0.62, 0.63]
assert [round(by_method.loc[m, "idle_mean"], 2) for m in ("HC", "SA-HC")] == [0.25, 0.24]
# sensitivity check with the cooler annealing setting
assert improved_by_setting.idxmax() == (0.2, 0.01) and improved_by_setting.max() == 45 and len(improved_by_setting) == 9
assert [sens_feasible[m, 1.0] for m in ("HC", "SA", "SA-repeat", "SA-cool", "SA-HC", "SA-HC-cool")] == [368, 386, 388, 371, 387, 373]
assert [sens_feasible[m, 5.0] for m in ("HC", "SA", "SA-repeat", "SA-cool", "SA-HC", "SA-HC-cool")] == [381, 405, 404, 395, 405, 397]
assert all(0.06 < 1 - sens_evals[b, "SA-repeat"] / sens_evals[b, "SA"] < 0.07 for b in BUDGETS)
assert [len(sens_common[b]) for b in BUDGETS] == [24, 38]


def check_penalty_pair(g, instances, first, second, diff, counts):
    assert g["instances"] == instances
    same(g["first_mean"], first, 4)
    same(g["second_mean"], second, 4)
    same(g["mean_diff"], diff, 4)
    assert (g["first_lower"], g["ties"], g["second_lower"]) == counts


# Switching within each session on the same four-method subset at five seconds.
assert (len(switch_ids), bad, 3 * bad) == (39, 48, 144)
assert switch_medians.count().to_dict() == {"SA": 48, "SA-HC": 48, "SA-cool": 41, "SA-HC-cool": 42}
assert sens_repaired[5.0][switch_methods].to_dict() == {"SA": 144, "SA-HC": 144, "SA-cool": 134, "SA-HC-cool": 136}
check_penalty_pair(switch_stats["Warm"], 39, 0.3327, 0.6229, -0.2903, (38, 0, 1))
check_penalty_pair(switch_stats["Cool"], 39, 0.3195, 0.3101, 0.0093, (10, 5, 24))
assert switch_stats["Warm"]["interval"] == "−0.3408 to −0.2374"
assert switch_stats["Cool"]["interval"] == "−0.0011 to 0.0191"

# Temperature contrasts for plain SA within the later session.
for b, repairs_by_setting, gap in [(1.0, (127, 110), (4.1975, 1.4815, 7.1605)),
                                   (5.0, (143, 134), (2.2222, 0.4938, 4.4444))]:
    assert tuple(sens_repaired[b][["SA-repeat", "SA-cool"]]) == repairs_by_setting
    assert tuple(round(v, 4) for v in sens_gaps["SA-repeat", "SA-cool", b]) == gap
start_means = {(m, b): round(sens_start_ok[b][sens_start_ok[b]["method"] == m]["SL"].mean(), 4)
               for m in ("SA-repeat", "SA-cool") for b in BUDGETS}
assert start_means == {("SA-repeat", 1.0): 0.4671, ("SA-repeat", 5.0): 0.4502, ("SA-cool", 1.0): 0.3629, ("SA-cool", 5.0): 0.2575}
temp_pairs = {b: sens_pairs["SA-repeat", "SA-cool", b, "infeasible starts"] for b in BUDGETS}
check_penalty_pair(temp_pairs[1.0], 28, 0.6779, 0.3992, 0.2787, (0, 0, 28))
check_penalty_pair(temp_pairs[5.0], 40, 0.6340, 0.3142, 0.3198, (0, 0, 40))

# Cross-session comparisons with the original warm two-stage search and hill climbing.
for b, gap in [(1.0, (3.9506, 0.9877, 7.1605)), (5.0, (2.4691, 0.7407, 4.6914))]:
    assert tuple(round(v, 4) for v in sens_gaps["SA-HC", "SA-cool", b]) == gap
on_starts = {b: sens_pairs["SA-cool", "HC", b, "feasible starts"] for b in BUDGETS}
assert (on_starts[1.0]["instances"], on_starts[1.0]["second_lower"]) == (87, 57)
assert (on_starts[5.0]["first_lower"], on_starts[5.0]["second_lower"]) == (51, 25)
versus_two_stage = {group: sens_pairs["SA-cool", "SA-HC", 1.0, group]
                    for group in ("infeasible starts", "feasible starts", "all starts")}
check_penalty_pair(versus_two_stage["infeasible starts"], 27, 0.3888, 0.4331, -0.0443, (17, 4, 6))
check_penalty_pair(versus_two_stage["feasible starts"], 87, 0.3631, 0.3460, 0.0171, (16, 14, 57))
check_penalty_pair(versus_two_stage["all starts"], 114, 0.3692, 0.3666, 0.0026, (33, 18, 63))
check_penalty_pair(sens_pairs["SA-cool", "SA-HC", 5.0, "infeasible starts"], 41, 0.3144, 0.3374, -0.0230, (26, 2, 13))
common_gap = [sens_common[b]["SA-HC"].mean() - sens_common[b]["SA-cool"].mean() for b in BUDGETS]
assert [round(g, 2) for g in common_gap] == [0.03, 0.02]
print("the numerical claims checked here match the archived results")
