# end-to-end-drug-discovery-platform

Automation of the Deep Docking (DD) protocol end to end on Digital Research
Alliance of Canada clusters, developed in the Gentile lab. A SMILES library and
a receptor go in; a ranked, docked set of candidate binders comes out, with
every stage submitted to Slurm and resumable after a failure.

Based on Gentile *et al.*, *Nature Protocols* **17**, 672-697 (2022).

## The three stages

| Stage | Module | What it does | Run it |
|-------|--------|--------------|--------|
| I-II | [`dd_prep/`](dd_prep) | Filter, enumerate stereoisomers and tautomers, chunk, fingerprint. Once per library. | `bash dd_prep/slurm/setup_cluster.sh` |
| III-VII | [`dd_active_learning/`](dd_active_learning) | Iterative sample → dock → train → infer loop that shrinks the library to its predicted top fraction. Once per target. | `bash dd_active_learning/setup_active_learning.sh` |
| VIII | [`dd_final_docking/`](dd_final_docking) | Dock the survivors properly and merge into one scored, sorted SDF. | `python dd_final_docking/dd_final_docking_wizard.py --config campaign.yaml` |

Each stage consumes the previous stage's output directory; they are separate
because library prep is paid once per library while a campaign is paid once per
target.

## Documentation

Full manuals live in [`docs/`](docs); each module folder holds a short README
pointing into them.

- [01 - Library preparation](docs/01-library-preparation.md)
- [02 - Active-learning campaign](docs/02-active-learning.md)
- [03 - Final docking](docs/03-final-docking.md) and the
  [final-docking wizard](docs/03-final-docking-wizard.md)

## Layout

```
dd_prep/              Stage I-II package (+ slurm/ submission scripts)
dd_active_learning/   Stage III-VII scripts (+ env/ environment specs)
dd_final_docking/     Stage VIII engine and wizard
configs/              Committed config templates, one folder per stage
docs/                 Manuals
examples/             Small sample inputs (demo receptor and reference ligand)
logs/                 Slurm log destination (kept empty in git)
```

`dd_final_docking/` resolves `dd_active_learning/` as a sibling directory at
import time, so the two must stay side by side at the repository root.

## Install

```bash
git clone <repo-link>
cd end-to-end-drug-discovery-platform
pip install .            # installs dd_prep and the dd-prep entry point
```

`dd_active_learning/` and `dd_final_docking/` are run as scripts, not installed;
their environment is built by `dd_active_learning/setup_active_learning.sh` from
[`dd_active_learning/env/`](dd_active_learning/env).

Configuration templates are in `configs/`. Copy one, edit it, and keep one
config file per library or per target so each run has a record of its settings.
