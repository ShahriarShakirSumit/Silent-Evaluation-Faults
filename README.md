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

The experiments use the night subset of the
[EuroCity Persons](https://eurocity-dataset.tudelft.nl/) dataset, which has its own licence and is not
included here. Prepare it in YOLO format and set the paths in the `DATASETS` table at the top of
`2_corrected_harness/runner.py`. Then, for example:

```bash
cd 2_corrected_harness
python runner.py --strategy fedavg --dataset ecp --attack none --rounds 12 --seed 1 --tag fedavg_clean
python runner.py --help   # all options
```

`client_fix.py` seeds the detector library's data loader from the run seed. The runs in
`4_run_records/` used the library's fixed loader seed (Section 5.1 of the paper); to reproduce their
data order exactly, disable the block in `client_fix.py` that patches `InfiniteDataLoader`.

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
