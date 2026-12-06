# Code cells of FinalProject_Chen_Wang_Merino.ipynb. scripts/build_report.py places each "# %% name"
# block at the matching "%% nb:code name" marker in report/FinalProject_Chen_Wang_Merino.tex.
# Running the notebook writes every table and figure of the PDF to report/tables and report/figures.

# %% setup
import gzip
import json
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
STYLE = {"Greedy": ("#7f7f7f", "s", "--"), "HC": ("#0072B2", "o", "-"), "SA": ("#D55E00", "^", "-"),
         "GA": ("#009E73", "D", "-"), "SA-HC": ("#CC79A7", "P", "-")}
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


def show_table(df, name, caption):
    """Display a numbered table of preformatted strings and write report/tables/<name>.tex."""
    _numbers["Table"] += 1
    display(Markdown(f"**Table {_numbers['Table']}.** {caption}"))
    display(df)
    grouped = isinstance(df.columns, pd.MultiIndex)
    lines = [r"\begin{table}[H]\centering\small", rf"\caption{{{_tex(caption)}}}\label{{tab:{name}}}",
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
    fig.savefig(REPORT / "figures" / f"{name}.pdf")
    (REPORT / "figures" / f"{name}.tex").write_text(
        r"\begin{figure}[H]\centering" + rf"\includegraphics[width={width}\linewidth]{{{name}.pdf}}"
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
    d = frame[frame["method"] == method]
    return d.groupby("instance").agg(all_feasible=("feasible", "all"),
                                     solved=("feasible", lambda f: f.sum() >= 2), SL=("SL", "median"))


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

fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7), layout="constrained")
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
            f"Feasible development runs out of 81 for each configuration. {baseline} runs start from a feasible "
            "greedy timetable, so a count of 63 means no run was repaired. Boxes mark the selected settings.")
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
    print(f"{label} annealing setting {setting}: {tuning_compare[label]}")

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
show_table(table, "feasibility", "Held-out feasibility rate (%) by target utilization. Greedy has one run "
           "per instance; each search method has three.")

fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.45), sharey=True, layout="constrained")
for ax, n in zip(axes, sorted(allr["n_courses"].unique())):
    sub = allr[allr["n_courses"] == n]
    for m in METHODS:
        color, marker, line = STYLE[m]
        rate = 100 * sub[sub["method"] == m].groupby("u_target")["feasible"].mean()
        ax.plot(rate.index, rate.values, marker=marker, ls=line, color=color, ms=4, lw=1.2, label=NAMES[m])
    ax.set(title=f"{n} courses", xlabel="Target utilization $u$", xticks=[0.4, 0.6, 0.8])
    ax.grid(alpha=0.25)
axes[0].set_ylabel("Feasible runs (%)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
show_figure(fig, "held-out-feasibility",
            "Held-out feasibility by course count and target utilization. Each point covers 15 instances.")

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
           "repaired an infeasible start.")

fig, ax = plt.subplots(figsize=(WIDTH * 0.8, 2.4), layout="constrained")
position, ticks = 0, []
for u in [0.4, 0.6, 0.8]:
    for m in METHODS:
        values = feasible[(feasible["u_target"] == u) & (feasible["method"] == m)]["SL"]
        box = ax.boxplot(values, positions=[position], widths=0.65, patch_artist=True, showfliers=False,
                         medianprops={"color": "black"})
        box["boxes"][0].set_facecolor(STYLE[m][0])
        position += 1
    ticks.append(position - 2.5)
    position += 1
ax.set_xticks(ticks, ["$u = 0.4$", "$u = 0.6$", "$u = 0.8$"])
ax.set_ylabel("$S/L$ of feasible runs")
ax.legend([plt.Rectangle((0, 0), 1, 1, color=STYLE[m][0]) for m in METHODS], [NAMES[m] for m in METHODS],
          ncols=2, loc="upper left")
show_figure(fig, "preference-penalties",
            "Penalty per meeting among all feasible runs. Boxes show quartiles and whiskers the most extreme "
            "values within 1.5 interquartile ranges.", width=0.8)

# %% paired
def paired(frame, a, b):
    x, y = per_instance(frame, a), per_instance(frame, b)
    joined = x.join(y, lsuffix="_a", rsuffix="_b")
    both = joined[joined["all_feasible_a"] & joined["all_feasible_b"]]
    diff = both["SL_a"] - both["SL_b"]
    only_a = int((joined["solved_a"] & ~joined["solved_b"]).sum())
    only_b = int((~joined["solved_a"] & joined["solved_b"]).sum())
    return {"joint": len(both), "a_lower": int((diff < 0).sum()), "ties": int((diff == 0).sum()),
            "b_lower": int((diff > 0).sum()), "mean": diff.mean(), "median": diff.median(),
            "wilcoxon": wilcoxon(both["SL_a"], both["SL_b"], zero_method="pratt").pvalue,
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
print("feasible-start runs that returned the greedy penalty:",
      {m: f"{int(d['same'].sum())} of {len(d)}" for m, d in unchanged.groupby("method")})
improved = {m: int((d.groupby("instance")["S"].median() < d.groupby("instance")["greedy_S"].first()).sum())
            for m, d in unchanged.groupby("method")}
print("feasible-start instances (of 87) where the median penalty improved on greedy:", improved)

# %% hypothesis1
sa, hc = per_instance(allr, "SA"), per_instance(allr, "HC")
joint = sa.join(hc, lsuffix="_sa", rsuffix="_hc")
joint = joint[joint["all_feasible_sa"] & joint["all_feasible_hc"]].join(start[["n_courses", "u_target", "L"]])
# Subtract integer median penalties before normalizing so equal fractions stay tied in the rank test.
median_penalty = stoch.groupby(["instance", "method"])["S"].median().unstack()
joint["diff"] = (median_penalty["SA"] - median_penalty["HC"]) / joint["L"]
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
    summary.append(interval(f"{a} minus {b} feasibility (percentage points)",
                            100 * (by_instance[a] - by_instance[b]).mean(), 100 * (boot[a] - boot[b]), 1))
sa, ga = per_instance(allr, "SA"), per_instance(allr, "GA")
both = sa["all_feasible"] & ga["all_feasible"]
diff = (sa.loc[both, "SL"] - ga.loc[both, "SL"]).to_numpy()
draws = rng.integers(len(diff), size=(repeats, len(diff)))
summary.append(interval("SA minus GA penalty per meeting ($S/L$)", diff.mean(), diff[draws].mean(axis=1), 4))
show_table(pd.DataFrame(summary).set_index("Measure"), "bootstrap",
           "Estimates with 95% percentile intervals from 10,000 instance-level bootstrap samples.")

# %% compute
bad_start = stoch[stoch["greedy_H"] > 0]
rows = {}
for m in SEARCH:
    d, fixed = stoch[stoch["method"] == m], bad_start[bad_start["method"] == m]
    rows[NAMES[m]] = {"Evaluations per search": f"{d['evals'].mean():,.0f}",
                      "Repaired runs": f"{int(fixed['feasible'].sum())} of {len(fixed)}",
                      "Repaired (%)": pct(fixed["feasible"].mean()),
                      "Median s to feasible": num(fixed["first_feasible_time"].median(), 2)}
table = pd.DataFrame(rows).T
table.index.name = "Method"
show_table(table, "compute", "Search effort and repair on the Windows run: mean objective evaluations per "
           "one-second search, repairs of the 48 infeasible greedy starts (three runs each), and median CPU "
           "seconds to the first feasible timetable among successful repairs.")

greedy_time = test.groupby("n_courses")["greedy_time"].agg(["mean", "max"])
print("greedy construction CPU seconds on macOS by size:")
print(greedy_time.round(3))

fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.4), layout="constrained", width_ratios=[1.35, 1])
budget = runs["budget"].iloc[0]
times = np.linspace(0, budget, 65)
for m in SEARCH:
    color, _, line = STYLE[m]
    first = stoch[stoch["method"] == m]["first_feasible_time"].fillna(np.inf).to_numpy()
    axes[0].plot(times, [100 * (first <= t).mean() for t in times], color=color, ls=line, lw=1.3, label=NAMES[m])
axes[0].axhline(100 * (test["greedy_H"] == 0).mean(), color=STYLE["Greedy"][0], ls="--", lw=1, label="Greedy start")
axes[0].set(xlabel="CPU seconds after the greedy start", ylabel="Runs feasible so far (%)")
axes[0].grid(alpha=0.25)
axes[0].legend(loc="upper left")
parts = stoch[stoch["feasible"]].groupby("method")[["G", "U", "C"]].sum().loc[SEARCH]
share = 100 * parts.div(parts.sum(axis=1), axis=0)
bottom = np.zeros(len(share))
for part, color, label in zip("GUC", ["#56B4E9", "#E69F00", "#999999"],
                              ["Idle periods ($G$)", "Undesirable periods ($U$)", "Extra rooms ($C$)"]):
    axes[1].bar(range(len(share)), share[part], bottom=bottom, color=color, label=label, width=0.6)
    bottom += share[part].to_numpy()
axes[1].set_xticks(range(len(share)), ["Hill\nclimbing", "Simulated\nannealing", "Genetic\nalgorithm"])
axes[1].set(ylabel="Share of preference penalty (%)", ylim=(0, 100))
axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=1, frameon=False)
show_figure(fig, "search-performance", "Left: share of runs that had reached feasibility by each CPU time. "
            "Right: composition of the preference penalty among feasible runs.")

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
           "each instance's median room capacity; rejected generation attempts; and greedy feasibility.")
pooled = {u: float(np.median([c for i in test[test["u_target"] == u]["instance"]
                              for c in Instance.load(f"data/instances/test/{i}.json").room_capacity]))
          for u in (0.4, 0.6, 0.8)}
print("median capacity pooled over all rooms at each utilization:", pooled)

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
show_table(table, "extension-feasibility", f"Follow-up experiment on {len(ext_inst)} new instances, all methods on "
           f"one macOS machine. Feasible runs, repairs of the {bad} infeasible greedy starts (three runs each), and "
           "mean objective evaluations per run at each search budget.")

rng = np.random.default_rng(188)
gaps = []
for b in BUDGETS:
    by_inst = ext[ext["budget"] == b].pivot_table(index=["n_courses", "u_target", "instance"], columns="method",
                                                  values="feasible", aggfunc="mean")[EXT]
    boot = stratified_bootstrap(by_inst, rng)
    for other in ("HC", "SA", "GA"):
        low, high = np.percentile(100 * (boot["SA-HC"] - boot[other]), [2.5, 97.5])
        gaps.append({"Budget": f"{b:g} s", "Comparison": f"Two-stage minus {NAMES[other].lower()}",
                     "Difference (points)": num(100 * (by_inst["SA-HC"] - by_inst[other]).mean(), 1),
                     "95% interval": f"{num(low, 1)} to {num(high, 1)}"})
table = pd.DataFrame(gaps).set_index("Budget")
show_table(table, "extension-gaps", "Feasibility of the two-stage search minus each other method on the new "
           "instances, in percentage points, with instance-level bootstrap intervals.")

# Penalties. On a feasible greedy start the two-stage search is hill climbing by construction, so the
# informative comparison is on instances whose greedy start was infeasible.
rows, common_means, common_counts = {}, {}, {}
for b in BUDGETS:
    at_budget = ext[(ext["budget"] == b) & (ext["method"] != "Greedy")]
    easy, hard = at_budget[at_budget["greedy_H"] == 0], at_budget[at_budget["greedy_H"] > 0]
    medians = pd.DataFrame({m: per_instance(hard, m)["SL"].where(per_instance(hard, m)["all_feasible"]) for m in EXT})
    common = medians.dropna()
    common_means[b], common_counts[b] = common.mean(), len(common)
    for m in EXT:
        fixed = hard[(hard["method"] == m) & hard["feasible"]]
        rows.setdefault(NAMES[m], {}).update({
            (f"{b:g} s", "Start feasible"): num(easy[easy["method"] == m]["SL"].mean()),
            (f"{b:g} s", "Repaired"): num(fixed["SL"].mean()),
            (f"{b:g} s", "Common"): num(common[m].mean())})
table = pd.DataFrame(rows).T
table.columns = pd.MultiIndex.from_tuples(table.columns)
table.index.name = "Method"
show_table(table, "extension-penalty", "Mean penalty per meeting ($S/L$) on the new instances: runs whose greedy "
           "start was feasible, each method's repaired runs, and per-instance medians on the common "
           f"infeasible-start instances that every method repaired in every run ({common_counts[BUDGETS[0]]} instances at {BUDGETS[0]:g} s, "
           f"{common_counts[BUDGETS[-1]]} at {BUDGETS[-1]:g} s).")
# Exploratory: at five seconds annealing and the two-stage search both repair every infeasible start,
# so they can be compared on all of them without selecting instances.
slow_hard = ext[(ext["budget"] == BUDGETS[-1]) & (ext["greedy_H"] > 0)]
pairwise = per_instance(slow_hard, "SA-HC").join(per_instance(slow_hard, "SA"), lsuffix="_two", rsuffix="_sa")
assert pairwise["all_feasible_two"].all() and pairwise["all_feasible_sa"].all()
print(f"{BUDGETS[-1]:g} s, all {len(pairwise)} infeasible-start instances: two-stage lower on "
      f"{int((pairwise['SL_two'] < pairwise['SL_sa']).sum())}, annealing lower on "
      f"{int((pairwise['SL_sa'] < pairwise['SL_two']).sum())}; mean per-instance median S/L "
      f"{pairwise['SL_two'].mean():.3f} against {pairwise['SL_sa'].mean():.3f}")
print("greedy feasibility by target utilization on the new instances:",
      ext_inst.groupby("u_target")["greedy_H"].agg(lambda h: round(100 * (h == 0).mean())).to_dict())

fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.5), layout="constrained", width_ratios=[1.25, 1])
long = ext[ext["budget"] == BUDGETS[-1]]
times = np.linspace(0, BUDGETS[-1], 201)
for m in EXT:
    color, _, line = STYLE[m]
    first = long[long["method"] == m]["first_feasible_time"].fillna(np.inf).to_numpy()
    axes[0].plot(times, [100 * (first <= t).mean() for t in times], color=color, lw=1.3,
                 ls="--" if m == "SA-HC" else line, label=NAMES[m])
axes[0].axhline(100 * greedy_ok / len(ext_inst), color=STYLE["Greedy"][0], ls=":", lw=1, label="Greedy start")
axes[0].set(xlabel=f"CPU seconds after the greedy start ({BUDGETS[-1]:g} s runs)", ylabel="Runs feasible so far (%)")
axes[0].grid(alpha=0.25)
axes[0].legend(loc="lower right")
x = np.arange(len(EXT))
for k, b in enumerate(BUDGETS):
    axes[1].bar(x + (k - 0.5) * 0.38, common_means[b][EXT], width=0.36, color=[STYLE[m][0] for m in EXT],
                alpha=0.5 if k == 0 else 1.0)
axes[1].set_xticks(x, ["HC", "SA", "GA", "SA, then HC"])
axes[1].set(ylabel="$S/L$ after repair, common instances", ylim=(0, 0.8))
axes[1].legend([plt.Rectangle((0, 0), 1, 1, color="#555555", alpha=a) for a in (0.5, 1.0)],
               [f"{b:g} s ({common_counts[b]} instances)" for b in BUDGETS], loc="upper right")
show_figure(fig, "extension", "Follow-up experiment. Left: share of runs that had reached feasibility by each CPU "
            "time in the five-second runs. Right: mean penalty per meeting on the infeasible-start instances that "
            "every method repaired in every run; the two budgets cover different sets of instances.")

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


# The 87 follow-up instances with a feasible greedy start, where every method schedules the same meetings.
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
table.columns = pd.MultiIndex.from_tuples([("Idle periods per day", "Mean cohort"), ("Idle periods per day", "Worst cohort"),
                                           ("Edge meetings per week", "Mean cohort"),
                                           ("Edge meetings per week", "Worst cohort")])
table.index = pd.Index([NAMES[m] for m in ["Greedy"] + EXT], name="Method")
show_table(table, "cohorts", f"Cohort burden at one second on the {len(starts)} follow-up instances with a feasible "
           "greedy start: idle periods per day and meetings in the first or last period of a day per week, for the "
           "mean and maximum across cohorts, calculated separately for each measure (median over seeds, mean over "
           f"instances). Weekly meeting loads averaged {mean_load:.1f} per cohort and {max_load:.1f} for the busiest cohort.")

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
      f"{int(trade_example['S'])}; worst cohort's edge meetings per week "
      f"{int(starts.loc[trade_example['instance'], 'edge_worst'])} -> {int(trade_example['edge_worst'])}")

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
fig, ax = plt.subplots(figsize=(WIDTH, 4.0))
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
            f"($G = {score['G']}$, $U = {score['U']}$, $C = {score['C']}$). Each entry is a course and its room.")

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
same(test["greedy_time"].max(), 0.159, 3)
assert [round(v, 3) for v in greedy_time["mean"]] == [0.013, 0.051, 0.130]
overall = allr.groupby("method")["feasible"].mean()
same(100 * (overall["HC"] - overall["Greedy"]), 12.6, 1)
same(100 * (overall["GA"] - overall["Greedy"]), 18.3, 1)
by_u = test.groupby("u_target")["greedy_H"].agg(lambda h: int((h == 0).sum()))
assert [int(by_u[u]) for u in (0.4, 0.6, 0.8)] == [35, 31, 21] and (round(100 * 35 / 45), round(100 * 21 / 45)) == (78, 47)
quoted_intervals = {"GA minus SA feasibility (percentage points)": ("2.2", "−1.5 to 5.9"),
                    "GA minus HC feasibility (percentage points)": ("5.7", "2.5 to 9.1"),
                    "SA minus HC feasibility (percentage points)": ("3.5", "−0.2 to 7.2"),
                    "SA minus GA penalty per meeting ($S/L$)": ("0.0205", "0.0106 to 0.0334")}
for row in summary:
    if row["Measure"] in quoted_intervals:
        assert (row["Estimate"], row["95% interval"]) == quoted_intervals[row["Measure"]], row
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
assert BUDGETS == [1.0, 5.0] and len(ext_inst) == 135 and (greedy_runs_ok := int((ext_inst["greedy_H"] == 0).sum())) == 87
assert quick.groupby("method")["feasible"].sum().to_dict() == {"GA": 385, "HC": 368, "SA": 386, "SA-HC": 387}
repairs = {b: d[d["greedy_H"] > 0].groupby("method")["feasible"].sum().to_dict() for b, d in zip(BUDGETS, (quick, slow))}
assert repairs[1.0] == {"GA": 124, "HC": 107, "SA": 125, "SA-HC": 126}
assert repairs[5.0] == {"GA": 140, "HC": 120, "SA": 144, "SA-HC": 144}
assert gaps[0]["Difference (points)"] == "4.7" and gaps[0]["95% interval"] == "1.5 to 8.1"
assert 48000 <= quick.groupby("method")["evals"].mean().min() and quick.groupby("method")["evals"].mean().max() <= 50000
easy_quick = quick[quick["greedy_H"] == 0].groupby("method")["SL"].mean()
assert [round(easy_quick[m], 3) for m in ("SA-HC", "HC", "SA")] == [0.345, 0.346, 0.467]
assert common_counts == {1.0: 19, 5.0: 34}
by_u = ext_inst.groupby("u_target")["greedy_H"].agg(lambda h: int((h == 0).sum()))
assert [int(by_u[u]) for u in (0.4, 0.6, 0.8)] == [29, 31, 27]
hard_quick = quick[quick["greedy_H"] > 0]
medians = pd.DataFrame({m: per_instance(hard_quick, m)["SL"].where(per_instance(hard_quick, m)["all_feasible"])
                        for m in EXT}).dropna()
assert (int((medians["SA-HC"] < medians["SA"]).sum()), int((medians["SA-HC"] < medians["GA"]).sum()),
        int((medians["HC"] < medians["SA-HC"]).sum()), len(medians)) == (18, 17, 12, 19)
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
assert (len(pairwise), int((pairwise["SL_two"] < pairwise["SL_sa"]).sum())) == (48, 47)
assert (round(pairwise["SL_two"].mean(), 3), round(pairwise["SL_sa"].mean(), 3)) == (0.342, 0.649)
assert (traded["instance"].nunique(), len(starts), len(searched)) == (24, 87, 87 * 4 * 3)
assert (int(start_s[trade_example["instance"]]), int(trade_example["S"])) == (9, 6)
assert (weekly_loads[example_instance][example_cohort], example_before, example_after) == (12, 2, 3)
assert (round(mean_load, 1), round(max_load, 1)) == (15.5, 20.3)
assert (int(starts.loc[trade_example["instance"], "edge_worst"]), int(trade_example["edge_worst"])) == (2, 3)
assert [round(by_method.loc[m, "idle_worst"], 2) for m in ("HC", "SA-HC")] == [0.62, 0.63]
assert [round(by_method.loc[m, "idle_mean"], 2) for m in ("HC", "SA-HC")] == [0.25, 0.24]
print("the numerical claims checked here match the archived results")
