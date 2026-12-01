# dd_final_docking — Stage VIII: final docking

Docks the survivors of the last campaign iteration properly and merges them into
one best-pose-per-molecule, score-sorted SDF — the handoff file.

```bash
python dd_final_docking/dd_final_docking_wizard.py --config campaign.yaml
```

`dd_final_docking.py` is the execution engine (`select` / `prepare` / `dock` /
`merge`); the wizard is a campaign-aware wrapper around it. Both add the sibling
`dd_active_learning/` directory to `sys.path`, so these two folders must remain
side by side.

- Manuals: [`../docs/03-final-docking.md`](../docs/03-final-docking.md),
  [`../docs/03-final-docking-wizard.md`](../docs/03-final-docking-wizard.md)
