# COGS 188 Final Project

## University Course Timetabling with Search and Evolutionary Optimization

**Team:** Derrick Chen, Zhen Wang, and Daira Merino

University course timetabling involves assigning classes to rooms and time slots while avoiding conflicts and accommodating scheduling preferences. This project evaluates how different search methods handle that task using 162 synthetic scheduling problems and 135 additional problems for a follow-up experiment. The problems were calibrated using class sizes, meeting frequencies, and room capacities from public UC San Diego records. For each problem, the search methods started from the same greedy timetable. We measured how often each method resolved all scheduling conflicts and, among feasible timetables, compared penalties for gaps, undesirable time slots, and room changes.

- [Project proposal](Proposal_Project_Chen_Wang_Merino.ipynb)
- [Final report notebook](FinalProject_Chen_Wang_Merino.ipynb), [submission PDF](output/pdf/FinalProject_Chen_Wang_Merino.pdf), and [LaTeX source](report/FinalProject_Chen_Wang_Merino.tex)
- [Data sources and calibration](data/README.md)

## Repository layout

| Location | Contents |
|---|---|
| `timetabling/` | Instance generator, shared scoring and validation in `score.py`, greedy construction, local search in `sa.py` (annealing, hill climbing, and the two-stage search), and genetic search in `ga.py`. |
| `scripts/run_experiments.py` | Generates instances, tunes on development instances, and runs the held-out comparison. |
| `scripts/run_extension.py` | Follow-up experiment: 135 follow-up instances, all methods plus the two-stage search, one- and five-second budgets, on one machine. |
| `scripts/build_report.py` | Rebuilds the notebook, every table and figure, and the PDF from the saved results. |
| `scripts/run_sensitivity.py` | Post hoc check on the follow-up instances: a cooler annealing setting for annealing and for the two-stage search, plus a repeat of the selected setting (`results/sensitivity_runs.csv`). |
| `scripts/acceptance_diagnostic.py` | Reruns the selected annealing setting on the development instances to record how often each kind of worsening move is accepted (`results/acceptance_diagnostic.csv`). |
| `scripts/calibrate.py` | Downloads the Fall 2025 schedule file at a pinned commit, applies the cleaning rules in `data/README.md`, and recomputes the calibration figures quoted in the report. |
| `report/` | LaTeX source of the report, the notebook's code cells (`analysis_cells.py`), and the generated tables and figures. |
| `data/instances/` | Development, test, and follow-up (`confirm/`) problems with their greedy starts. The generator’s feasibility certificates are in `hidden/`. |
| `results/` | Saved runs, tuning results, selected settings, and instance summaries used in the final report. `extension_assignments.jsonl.gz` and `sensitivity_assignments.jsonl.gz` hold every final timetable of the follow-up experiment and its sensitivity check. `prototypes/` keeps the exploratory runs that led to the two-stage search. |
| `tests/` | Unit tests for the CPU cutoff, the two-stage hand-off, and the integrity of the archived results. |

## Reproduce

Rebuild the report from the archived results (a few seconds). The archived build used Python 3.13, pandoc 3.8, and Tectonic 0.17.0:

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/build_report.py               # notebook, tables, figures, and PDF
```

`build_report.py` needs [pandoc](https://pandoc.org) and [Tectonic](https://tectonic-typesetting.github.io). The report text lives in `report/FinalProject_Chen_Wang_Merino.tex`. The script copies it into the notebook's Markdown cells, runs the notebook, which writes `report/tables/` and `report/figures/` and checks the numerical claims in the text against the archived results, and typesets `output/pdf/FinalProject_Chen_Wang_Merino.pdf`. Edit the text in the LaTeX file and the analysis in `report/analysis_cells.py`, not in the notebook.

Run a new timing experiment (in a separate copy of the repository):

```bash
python scripts/run_experiments.py            # main experiment, about 10 minutes on 8 cores
python scripts/run_extension.py              # follow-up experiment, about 45 minutes on 4 cores
python scripts/run_sensitivity.py            # sensitivity check, about 30 minutes on 4 cores
python scripts/acceptance_diagnostic.py      # acceptance rates, about half a minute
```

These commands overwrite the instances, greedy starts, selected settings, and results in place. The search clock starts after greedy construction, and each solver counts candidates scored within its budget of process CPU time, including annealing calibration moves and genetic repair trials. A faster machine evaluates more candidates in that time, so a rerun can select different parameters and will not reproduce the archived numbers; the checks in the report notebook are written for the archived results and will fail on new ones. The archived main experiment ran on Windows (about 8,000 to 9,500 evaluations per search); the follow-up ran on macOS (about 49,000 per second).

## AI acknowledgement

We, Derrick Chen, Zhen Wang, and Daira Merino, disclose the following use of AI in this project. Zhen used Claude Code and Codex to help develop and check scheduling code, run and analyze experiments, and draft and revise parts of the report. Codex generated the genetic algorithm from Zhen’s specification. Derrick used Codex to revise and test the CPU cutoff, rerun experiments, and prepare the bootstrap analysis, timetable figure, and printable report. Daira used Codex to refine the figures’ color schemes and gradients for readability.

The following attribution covers the repository modules, scripts, and report passages identified here as generated by the tools. **AIA Primarily AI**, Stylistic edits, Content edits, New content, Human-initiated, Reviewed, Claude Code and Codex v1.0 ([AI Attribution Toolkit](https://aiattribution.github.io/)).

Anthropic. (2026). [*Claude Code*](https://code.claude.com/docs/en/overview). OpenAI. (2026). [*Codex*](https://openai.com/codex/).
