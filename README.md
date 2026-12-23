# snptx-repro-chembl

Public reproducibility artifact for the **ChEMBL bioactivity GCN** result, one of the two [corrections on the record](https://snptx1.github.io/snptx-academic/pages/research.html#corrections) at the SNPTX academic site.

<img src="docs/readme/leak-restatement.png" width="520" alt="Bar chart. First reported accuracy 0.985 in April 2026. Corrected accuracy 0.676 in September 2026, below the majority-class baseline of 0.725.">

An early headline accuracy of 98.5 percent rested on two features that were transforms of the label. Corrected, it fell to 67.6 percent, below a 72.5 percent majority baseline.

[Research](https://snptx1.github.io/snptx-academic/pages/research.html) ·
[Corrections](https://snptx1.github.io/snptx-academic/pages/research.html#corrections) ·
[System](https://snptx1.github.io/snptx-academic/pages/system.html)

This is a carve-out of the private `snptx-core` codebase containing only the files needed to reproduce a single headline number. Fusion, NLP/vision modalities, autonomy, deployment infrastructure, and clinical data adapters live in the private repo.

## What this is

A deterministic CPU smoke test for the ChEMBL bioactivity GCN in `snptx-core`: a
determinism-and-plumbing artifact, **not** a competitive benchmark. Two leaky
features (`log_value` and `value_ratio`, both monotone transforms of the
label-defining `value_numeric`) have been removed, leaving a modest
structure/context-only bioactivity baseline.

```
dataset:  chembl_bioactivity (sample, ~4,685 graphs)
model:    GCN (3 layers, hidden=64, batch=32, lr=1e-3)
features: smiles_length, is_ic50, is_ec50, is_ki  (structure/context only)
seed:     42
n_train:  3,748
n_test:   937
accuracy: 0.6755602988260405
```

Bit-equal across runs at `seed=42`; ~15 s on CPU, no GPU required.

## Reproduce in 5 minutes

```bash
# prerequisites: python3.11, pip, make, git
# (Ubuntu/Debian: sudo apt install python3 python3-venv make git)
git clone https://github.com/snptx1/snptx-repro-chembl.git
cd snptx-repro-chembl
make install         # create .venv, install CPU-only deps (~1 min, ~200 MB download)
make repro-chembl    # ≈ 15s on CPU; no GPU required
cat results/metrics/chembl_smoke_result.json   # expect accuracy = 0.6755602988260405
```

The script pins seed 42 and writes a result summary to `results/metrics/chembl_smoke_result.json`.

## What's in this repo

| Path | Purpose |
| --- | --- |
| `repro_chembl.py` | One-shot orchestrator: adapter → split → graph build → train → eval |
| `src/adapters/chembl.py` | ChEMBL bioactivity → structure/context features (smiles_length, activity-type flags) |
| `src/adapters/{base,registry}.py` | Adapter framework (BaseAdapter, GraphAdapter, registry decorator) |
| `src/models/gnn.py` | 6 GNN architectures (GCN, GAT, GIN, GINE, MPNN, R-GCN) + factory |
| `workflow/scripts/train_gnn.py` | Generic GNN trainer with MLflow logging, deterministic seeding |
| `workflow/scripts/evaluate_gnn.py` | Eval harness producing accuracy/F1/precision/recall + embeddings |
| `data/raw/chembl/*.json` | ChEMBL approved drugs + bioactivity sample (CC-BY-SA 3.0) |
| `tests/test_gnn.py` | Unit tests for all 6 GNN architectures |

Total: ~16 source files, ~2,150 LOC, ~9 MB on disk.

## Requirements

- Python 3.11
- PyTorch 2.5.1 + CUDA 12.1 (recommended) or CPU
- PyTorch Geometric 2.7.0
- See [`requirements.txt`](requirements.txt) for full lock

## Data license

ChEMBL is distributed by the European Bioinformatics Institute under [CC-BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The two JSON files under `data/raw/chembl/` are sample slices; for the full database see [chembl.gitbook.io](https://chembl.gitbook.io/chembl-interface-documentation).

## Limitations

- Determinism-and-plumbing artifact, not a competitive benchmark: a single accuracy on a modest structure/context-only task (leaky features removed), no calibration, no bootstrap CIs, no leakage gates. The rigorous evaluation harness (cold splits, calibration, CIs) lives in `snptx-core`.
- Single-node molecular graphs with self-loops (the GCN is essentially operating as an MLP on the four structure/context features). This is a baseline; richer molecular graph featurizations are part of the broader benchmark.
- Bit-equal across CPU runs at `seed=42`; GPU runs may differ in the 4th decimal due to cuDNN non-determinism.

## Citation

If you use this code, please cite the SNPTX academic page:

> SNPTX. *An autonomous engine for biomedical discovery.* https://snptx1.github.io/snptx-academic/

## License

Code: MIT. Data: CC-BY-SA 3.0 (ChEMBL upstream).
