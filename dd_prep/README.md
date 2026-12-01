# dd_prep — Stage I-II: library preparation

Filters a SMILES library, enumerates stereoisomers and tautomers, splits it into
chunks and writes Morgan fingerprints, as a Slurm dependency chain. Run once per
library; the output feeds `dd_active_learning/`.

```bash
bash dd_prep/slurm/setup_cluster.sh          # interactive setup, writes my_run.yaml
bash dd_prep/slurm/submit_pipeline.sh        # submit the chain
bash dd_prep/slurm/status.sh                 # progress
```

- Python package: `dd_prep/` (installed with `pip install .`, CLI `dd-prep`)
- Submission scripts: [`slurm/`](slurm)
- Config templates: [`../configs/dd_prep/`](../configs/dd_prep)
- Manual: [`../docs/01-library-preparation.md`](../docs/01-library-preparation.md)
