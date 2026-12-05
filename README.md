# COGS 188 Final Project

## University Course Timetabling with Search and Evolutionary Optimization

**Team:** Derrick Chen, Zhen Wang, and Daira Merino

We tested four ways to build a university course timetable when several classes need the same rooms, instructors, or time slots. Public UC San Diego records supplied the class-size, meeting-frequency, and room-capacity distributions for 162 synthetic scheduling problems. Each search began with the same greedy timetable. We compared how often it could resolve every conflict and how many gaps, undesirable periods, and room changes remained once it did.

- [Project proposal](Proposal_Project_Chen_Wang_Merino.ipynb)
- [Final report notebook](FinalProject_Chen_Wang_Merino.ipynb), [submission PDF](output/pdf/FinalProject_Chen_Wang_Merino.pdf), and [LaTeX source](report/FinalProject_Chen_Wang_Merino.tex)
- [Data sources and calibration](data/README.md)

## Repository layout

| Location | Contents |
|---|---|
| `timetabling/` | Instance generator, shared scoring and validation in `score.py`, greedy construction, local search in `sa.py`, and genetic search in `ga.py`. |
| `scripts/run_experiments.py` | Generates instances, tunes on development instances, and runs the held-out comparison. |
| `data/instances/` | Development and test problems with their greedy starts. The generator’s feasibility certificates are in `hidden/`. |
| `results/` | Saved runs, tuning results, selected settings, and instance summaries used in the final report. |

## Reproduce

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/run_experiments.py            # about 10 minutes on 8 cores
jupyter nbconvert --to notebook --execute --inplace FinalProject_Chen_Wang_Merino.ipynb
```

To rebuild the submission PDF from the repository root with Tectonic, run `tectonic --outdir output/pdf report/FinalProject_Chen_Wang_Merino.tex`. The figures in `report/figures/` are vector exports of the notebook plots.

The search clock starts after greedy construction. Each solver counts candidates scored within one second of process CPU time, including annealing calibration moves and genetic repair trials. A faster machine can evaluate more candidates in that second, so a rerun can select different parameters and produce different schedules.

## AI assistance

We, Derrick Chen, Zhen Wang, and Daira Merino, disclose the following use of AI in our joint project. Zhen used Claude Code and Codex to develop and review the scheduling code and to draft the report. Codex generated the genetic algorithm from a specification. Derrick used Codex to revise the search cutoff, add regression tests, rerun the experiments, and prepare the bootstrap analysis, timetable figure, and printable report. Daira identified the UC San Diego data sources and wrote the proposal's calibration plan. Daira used Codex to check the final report against the course template and edit it for clarity. Codex also adapted the final PDF layout to the Gradescope template and checked citation links. The team used the Humanizer skill in Codex to edit the proposal, final report, and repository documentation. [Anthropic, *Claude Code*](https://code.claude.com/docs/en/overview) and [OpenAI, *Codex*](https://openai.com/codex/).

AIA Human-AI blend, Stylistic edits, Content edits, New content, Human-initiated, Claude Code and Codex v1.0 ([AI Attribution Toolkit](https://aiattribution.github.io/)).
