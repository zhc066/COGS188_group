# COGS 188 Final Project

## University Course Timetabling with Search and Evolutionary Optimization

**Team:** Derrick Chen, Zhen Wang, and Daira Merino

We tested ways to build a university course timetable when several classes need the same rooms, instructors, or time slots. Public UC San Diego records supplied the class-size, meeting-frequency, and room-capacity distributions for 162 synthetic scheduling problems, plus 135 more for a follow-up experiment. Each search began with the same greedy timetable. We compared how often it could resolve every conflict and how many gaps, undesirable periods, and room changes remained once it did.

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

The full acknowledgement appears under Footnotes in the final report.

**Zhen Wang's account.** For my part of the project, I developed most of the research ideas and designed most of the experiments. I wrote most of the text in my personal draft of the report and most of the code I was responsible for. While I was refining the proposal, Claude helped edit the text, checked reference details, and suggested comparing three levels of room utilization and including hill climbing to assess the effect of accepting worsening moves.

For the first version committed to the repository, Claude Code produced the files for the instance representation, greedy construction, annealing and hill climbing, and the experiment runner. It also helped implement the generator and scoring functions. Claude Code assembled the first report notebook with a script that reused material from the proposal. It supplied text for the abstract, the evaluation metrics, and several results passages. Codex generated the genetic algorithm from a specification, and I integrated it into the experiment pipeline.

For the follow-up, I used Claude Code to help implement and test the two-stage search. Claude Code wrote and ran the scripts for the follow-up and the cooler annealing experiment, drafted the corresponding results and discussion, and wrote the script that builds the notebook and PDF from a common source.

Codex corrected the two-stage search so that it switches to hill climbing immediately when temperature calibration finds a feasible timetable. It independently rescored the archived timetables, checked calculations and citations, and wrote the analysis code for the five-second comparison on the same 39 instances. Codex also revised the abstract, discussion, and conclusion to distinguish the planned comparisons from the post hoc results. My sections of the revised report combine my original writing with passages drafted or edited by both tools. I used Codex to phrase this acknowledgement from my account of my work.

The attribution for my research design, personal report draft, and individual code contributions is AIA Primarily human, Stylistic edits, Content edits, New content, Human-initiated, Reviewed, Claude Code and Codex v1.0.

The following attribution covers the repository modules, scripts, and report passages identified here as generated by the tools. AIA Primarily AI, Stylistic edits, Content edits, New content, Human-initiated, Reviewed, Claude Code and Codex v1.0 ([AI Attribution Toolkit](https://aiattribution.github.io/)).

**Other contributions.** Zhen first enforced the one-second search cutoff. Derrick used Codex to revise the search cutoff, add regression tests, rerun the experiments, and prepare the bootstrap analysis, timetable figure, and printable report. The team used the Humanizer skill in Codex to edit wording in the proposal, final report, and repository documentation. Daira's only use of AI was to adjust figure colors.

Anthropic. (2026). [*Claude Code*](https://code.claude.com/docs/en/overview) and OpenAI. (2026). [*Codex*](https://openai.com/codex/).
