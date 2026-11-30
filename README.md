# COGS 188 Final Project

## University Course Timetabling with Search and Evolutionary Optimization

**Team:** Derrick Chen, Zhen Wang, and Daira Merino

We compare a greedy baseline, simulated annealing, a hill-climbing ablation, and a genetic algorithm with conflict repair for scheduling university courses under resource and availability constraints, on synthetic instances calibrated with public UC San Diego data.

- [Project proposal](Proposal_Project_Chen_Wang_Merino.ipynb)
- [Final report](FinalProject_Chen_Wang_Merino.ipynb)
- [Data sources and calibration](data/README.md)

## Repository layout

- `timetabling/` — instance model, generator, objective and validator (`score.py`), greedy, simulated annealing and hill climbing (`sa.py`), genetic algorithm (`ga.py`), experiment pipeline
- `scripts/run_experiments.py` — generates instances, tunes on development instances, runs held-out tests
- `data/instances/` — generated development and test instances (hidden timetables in `hidden/`)
- `results/` — CSV outputs used by the final report

## Reproduce

```bash
pip install -r requirements.txt
python scripts/run_experiments.py            # about 10 minutes on 8 cores
jupyter nbconvert --to notebook --execute --inplace FinalProject_Chen_Wang_Merino.ipynb
```

Repository: https://github.com/zhc066/COGS188_group
