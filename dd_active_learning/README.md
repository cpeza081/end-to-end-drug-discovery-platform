# dd_active_learning — Stage III-VII: active-learning campaign

The iterative Deep Docking loop: sample, prepare ligands, dock, train, infer,
then keep the predicted top fraction and repeat. Run once per target against a
library prepared by `dd_prep/`.

```bash
bash dd_active_learning/setup_active_learning.sh                      # writes campaign.yaml
python dd_active_learning/dd_orchestrator.py --config campaign.yaml --dry-run
python dd_active_learning/dd_orchestrator.py --config campaign.yaml
python dd_active_learning/dd_status.py --config campaign.yaml
```

Scripts import each other as siblings, so this directory must stay flat.
`job_scripts/` is regenerated on every run and is not tracked.

- Environment specs: [`env/`](env)
- Config templates: [`../configs/dd_active_learning/`](../configs/dd_active_learning)
- Manual: [`../docs/02-active-learning.md`](../docs/02-active-learning.md)
