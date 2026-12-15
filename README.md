# RowLens

How many rows match a SQL query for a large, unusually cheap house? Multiplying the two filters' selectivities misses the relationship between price and floor area. RowLens learns that relationship from synthetic queries and checks when it changes.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python rowlens.py
python rowlens.py --query 0 12 82 99 0 99 0 99
```

The training command generates the model weights and reproduces the benchmark; it runs on CPU. On 2,000 held-out queries, the neural estimator reduced p95 smoothed Q-error from 35.66 to 2.05. When the price–area relationship changed, its p95 error rose to 46.94. The statistical baseline did better on that workload.

[Experiment, assumptions and reproduction steps](EXPERIMENT.md)
