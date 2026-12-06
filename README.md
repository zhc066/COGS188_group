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
| `scripts/run_extension.py` | Follow-up experiment: 135 new instances, all methods plus the two-stage search, one- and five-second budgets, on one machine. |
| `scripts/build_report.py` | Rebuilds the notebook, every table and figure, and the PDF from the saved results. |
| `scripts/acceptance_diagnostic.py` | Reruns the selected annealing setting on the development instances to record how often each kind of worsening move is accepted (`results/acceptance_diagnostic.csv`). |
| `report/` | LaTeX source of the report, the notebook's code cells (`analysis_cells.py`), and the generated tables and figures. |
| `data/instances/` | Development, test, and follow-up (`confirm/`) problems with their greedy starts. The generator’s feasibility certificates are in `hidden/`. |
| `results/` | Saved runs, tuning results, selected settings, and instance summaries used in the final report. `extension_assignments.jsonl.gz` holds every final timetable of the follow-up experiment. |

## Reproduce

Rebuild the report from the archived results (a few seconds):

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
```

These commands overwrite the instances, greedy starts, selected settings, and results in place. The search clock starts after greedy construction, and each solver counts candidates scored within its budget of process CPU time, including annealing calibration moves and genetic repair trials. A faster machine evaluates more candidates in that time, so a rerun can select different parameters and will not reproduce the archived numbers; the checks in the report notebook are written for the archived results and will fail on new ones. The archived main experiment ran on Windows (about 8,000 to 9,500 evaluations per search); the follow-up ran on macOS (about 49,000 per second).

## AI acknowledgement

The full statement is in the final report under Footnotes. In short: Zhen used Claude Code and Codex to revise the proposal, develop and review the scheduling code, draft the report, and, for the final revision, audit the results and add the two-stage search and follow-up experiment. Codex generated the genetic algorithm from a specification. Derrick used Codex to revise the search cutoff, add regression tests, rerun the experiments, and prepare the bootstrap analysis, timetable figure, and printable report. Daira's only use of AI was to adjust figure colors. [Anthropic, *Claude Code*](https://code.claude.com/docs/en/overview) and [OpenAI, *Codex*](https://openai.com/codex/).

AIA Human-AI blend, Stylistic edits, Content edits, New content, Human-initiated, Claude Code and Codex v1.0 ([AI Attribution Toolkit](https://aiattribution.github.io/)).
