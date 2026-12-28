# When the Metric Cannot See the Failure

**Silent Evaluation Faults in Byzantine-Robust Federated Learning** (TMLR)

Robust federated learning papers report results from evaluation code that their authors write
themselves. This paper audits one such pipeline, a federated pedestrian detector with a server-side
defense, and finds nine faults that left the reported numbers looking normal. It then shows why: the
metric the pipeline reports, each client's accuracy after its own local training, cannot see whether
the shared model works. The paper gives five tests that would have caught eight of the nine faults,
and validates them on an independent federated CNN.

A [video presentation](https://youtu.be/-M40WfClG9M) of the paper is available on YouTube.

This repository contains:

- the run records of all 112 training runs in the paper,
- scripts that regenerate every number and figure in the paper from those records,
- the five tests, ready to apply to your own federated learning evaluation,
- the fault-injection study used to validate the tests,
- the audited pipeline, and the same pipeline with its faults fixed.

## Repository layout

| Folder | Contents |
|---|---|
| `1_audited_source/` | The audited pipeline, its 38 campaign logs and 111 result files |
| `2_corrected_harness/` | The pipeline with its faults fixed; Sections 5 to 7 of the paper use it |
| `3_tests/` | The five tests (Section 8), the evaluation contracts (Appendix F) and the fault-injection study (Section 9) |
| `4_run_records/` | One JSON file per training run (112 runs) |
| `5_derived_results/` | Results computed from the run records and checkpoints |
| `6_regenerate/` | Scripts that produce the paper's numbers and figures |
| `CLAIMS.md` | Each claim in the paper and the file that supports it |

## Installation

```bash
git clone https://github.com/ShahriarShakirSumit/Silent-Evaluation-Faults.git
cd Silent-Evaluation-Faults

conda create -n sef python=3.10 -y
conda activate sef

pip install numpy scipy matplotlib   # numbers and figures
pip install torch                    # fault-injection study (a CPU build is enough)
```

Reproducing the numbers and figures needs no GPU and no dataset.

## Reproduce the paper's numbers and figures

Two large logs are stored compressed. Decompress them first:

```bash
cd 1_audited_source/original_logs
gzip -dk ablation_layers.log.gz P0_master.log.gz
cd ../..
```

Then run the three scripts:

```bash
cd 6_regenerate
python computed_values.py   # every number in the paper  -> computed_values.tex
python c6_values.py         # the fault-injection study   -> c6_values.tex
python make_figures.py      # the figures
cd ..
```

The two `.tex` files match, byte for byte, the ones the paper was built from.

## Run the tests and the fault-injection study

```bash
python 3_tests/falsification_suite.py                               # T2 and T4 on the audited pipeline
python 3_tests/fault_injection/drive.py                             # fault-injection study (Section 9; uses a GPU if present)
CUDA_VISIBLE_DEVICES= python 3_tests/fault_injection/replicate.py   # its replication on five data draws (Appendix G; CPU)
```

The fault-injection study injects nine faults, one at a time, into a small federated CNN with batch
normalisation trained on synthetic data, and records which tests fire. It needs no dataset.

## Train new runs

Training needs a GPU and:

```bash
pip install "flwr[simulation]==1.24.*" "ultralytics==8.3.*" "torch==2.6.*"
```

**1. Make a training folder.** The code runs from its own folder, called `ROOT` here. Run these commands
from the top of this repository:

```bash
export ROOT=/full/path/to/a/new/folder
mkdir -p "$ROOT/project/work/results" "$ROOT/data/yolo/client_configs"
cp -r 2_corrected_harness "$ROOT/project/harness"
cp -r 1_audited_source/fl 1_audited_source/experiments "$ROOT/"
cp 5_derived_results/federation_centre.json "$ROOT/project/work/results/"
sed -i "s|/ANON/fl_hod|$ROOT|" "$ROOT"/project/harness/*.py
```

**2. Add the dataset.** The experiments use the night subset of the
[EuroCity Persons](https://eurocity-dataset.tudelft.nl/) dataset, which has its own licence and is not
included here. Convert it to YOLO format with one class, `pedestrian`.

In `$ROOT/data/yolo/client_configs/`, write one file for each city: `client_budapest.yaml`,
`client_koeln.yaml`, `client_leipzig.yaml`, `client_lyon.yaml`, `client_prague.yaml`,
`client_roma.yaml` and `client_zagreb.yaml`. For example:

```yaml
path: /full/path/to/a/new/folder/data/yolo
train: client_configs/client_budapest_train.txt   # one image path per line
val: client_configs/client_budapest_val.txt
nc: 1
names: [pedestrian]
```

Write `ecp_global.yaml` in the same way for the pooled data. Its `val` entry lists the 580 validation
images that score the aggregated model.

**3. Make the start model.** The runs start from one shared model: YOLOv10-S with COCO weights, changed to
one class by one epoch of training on the Leipzig client. Only `--head mismatched` starts from the COCO
weights directly.

```bash
cd "$ROOT"
python -c "
from ultralytics import YOLO
m = YOLO('yolov10s.pt')   # downloads the COCO weights
m.train(data='data/yolo/client_configs/client_leipzig.yaml', epochs=1, imgsz=640, batch=4,
        optimizer='AdamW', lr0=0.001, val=False, save=False, plots=False)
m.save('project/work/yolov10s_nc1.pt')"
```

**4. Run.** For example:

```bash
cd "$ROOT/project/harness"
python runner.py --strategy fedavg --dataset ecp --attack none --rounds 12 --seed 1 --tag fedavg_clean
python runner.py --help   # all options
```

The result is `$ROOT/project/work/results/runs/fedavg_clean.json`. Seven clients train at once on one GPU.
On a smaller GPU, add `--gpu-frac 0.5` for two at once or `--gpu-frac 1.0` for one.

The attack `norm_centre_spoof` needs one more file, `$ROOT/project/work/results/q6_norm_layer.json`. It holds
the median update norm of a run without attack. The paper's runs used `{"median_norm": 68.81718}`.

`client_fix.py` seeds the detector library's data loader from the run seed. The runs in
`4_run_records/` used the library's fixed loader seed (Section 5.1 of the paper); to reproduce their
data order exactly, disable the block in `client_fix.py` that patches `InfiniteDataLoader`.

## Two details of the runs

- **Every client counts the same in the average.** Each client reports a sample count of 100
  (`1_audited_source/fl/client_yolo10s.py`, line 329), so the weights are equal. This holds for the audited
  pipeline and for all 112 runs.
- **The malicious clients do not share their updates.** Flower gives each simulated client its own copy of
  the attack, so ALIE, IPM, Min-Max and Min-Sum each work from one update. This keeps the ALIE and Min-Sum
  updates close to the honest one. The notes at the top of `2_corrected_harness/attacks_published.py` give
  the details.

## Where the nine faults are

All paths are inside `1_audited_source/`. Section numbers refer to the paper.

| Section | Fault | Where to look |
|---|---|---|
| 4.1 | Attacks never applied | `experiments/attacks/byzantine_attacks.py` defines `poison_data()`; `grep -rn "\.poison_data(" --include=*.py` finds no call |
| 4.2 | Detection head never aggregated | `fl/client_yolo10s.py`, `set_parameters` |
| 4.3 | Normalisation buffers never exchanged | `fl/client_yolo10s.py`, `get_parameters` (iterates `named_parameters()`, not `state_dict()`) |
| 4.4 | Screen input is a constant | `fl/client_yolo10s.py`, `_extract_bn_stats` (see `PROVENANCE.md` for the version used in the logged runs) |
| 4.5 to 4.7 | Screen faults | `fl/utils/quality_scoring.py`, `fl/server_strategies.py`; reference profiles in `data/bn_statistics/iara_config.json` |
| 4.8 | Seed never reaches training | `original_logs/robust_baselines.log`: every trainer line records `seed=0` |
| 4.9 | Averaging returns one tensor | `fl/server_strategies.py`, `_weighted_average`; clients then print `Not enough parameters` (`grep -c "Not enough parameters" original_logs/*.log`) |

## Run records

Each file in `4_run_records/` is one training run. It holds the configuration, the malicious clients,
the per-round mAP50 of the aggregated model on the held-out split, the per-round client-local metrics,
which clients the defense accepted and rejected, and the client update norms.
`6_regenerate/run_manifest.txt` lists the 112 runs.

## Citation

If you use this code or data, please cite the paper:

```bibtex
@article{sumit2027metric,
  title   = {When the Metric Cannot See the Failure: Silent Evaluation Faults in {Byzantine}-Robust Federated Learning},
  author  = {Shahriar Shakir Sumit and Murat Tahtali and Seyedali Mirjalili},
  journal = {Transactions on Machine Learning Research},
  issn    = {2835-8856},
  year    = {2027},
  url     = {https://openreview.net/forum?id=5KGwMSIngv}
}
```

## Licence

The code and the run records are released under the [MIT licence](LICENSE). The EuroCity Persons dataset and
the software packages named above have their own licences.
