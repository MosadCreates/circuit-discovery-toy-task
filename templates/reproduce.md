# Reproduce

## Install

Python 3.10 to 3.12.

```bash
git clone [[repo]]
cd circuit-discovery-toy-task
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # no NVIDIA GPU: requirements-cpu.txt
```

## Rebuild the tables, figures and documents

```bash
python src/report.py
```

This reads the saved results in `results/` and `audit/`, and rewrites the README, these pages and their
figures. It needs no GPU and no trained model. To check that the documents match the results without
changing anything:

```bash
python src/report.py --check
```

The text is in `templates/`. A name in double square brackets is replaced by a saved value.

## Repeat the study

Checkpoints are too large for git, so the experiments need models you train yourself. Existing run folders
are never overwritten, so use new names. In bash:

```bash
for s in 0 1 2 3 4; do
  python src/training/train.py --run_name my-seed$s --seed $s
  python src/run_analysis.py --run my-seed$s
done
python src/analysis/compare_seeds.py --runs my-seed{0,1,2,3,4} --out results/my-seeds
python src/analysis/claims.py --runs my-seed{0,1,2,3,4} --out results/my-claims
```

In PowerShell:

```powershell
foreach ($s in 0..4) {
  python src/training/train.py --run_name my-seed$s --seed $s
  python src/run_analysis.py --run my-seed$s
}
$runs = 0..4 | ForEach-Object { "my-seed$_" }
python src/analysis/compare_seeds.py --runs $runs --out results/my-seeds
python src/analysis/claims.py --runs $runs --out results/my-claims
```

Training took about [[train_minutes]] minutes per seed on an RTX 5060 laptop GPU. A CPU is much slower.

**The same seed can give a different model on a different system.** In a short check, the same seed gave
identical results twice on Windows. A full run of seed 0 on Linux, on the same GPU, did not match the saved
seed 0. Most of its key frequencies were the same, but not all, and shrinking its embedding left less
accuracy than in any of the saved main models. Removing the key frequencies still left it at chance, and
it still needed all four heads and many neurons. That run is not saved in this repo.

So expect your numbers to differ from the tables, sometimes by more than the seeds differ from each other.
Compare the conclusions, not the exact values.

## Other runs in this repo

| Runs | What they are | Config |
|---|---|---|
| `p113-noln-seed0` to `4` | The main models | `configs/training/default.yaml` |
| `p113-seed0` to `4` | First attempt, with LayerNorm | the `config.yaml` in each run folder |
| `p113-original-seed42` | The originally published settings, for the correction | `configs/training/original.yaml` |

For a quick try-out, `configs/training/fast-debug.yaml` trains a tiny p=13 model. It is for testing the
code only.

## Tests and site

```bash
pytest
mkdocs serve
```
