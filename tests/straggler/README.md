# Straggler detection tests

From the repository root, run `python -m pytest tests/straggler/unit/`. The suite
covers section sampling, callable wrappers, reporting intervals, historical and
cross-rank scores, thresholds, and rank-to-node mapping. Distributed section
tests spawn local processes with Gloo.

To exercise synchronized reporting on two ranks, run:

```sh
torchrun --standalone --nproc-per-node=2 tests/straggler/unit/test_reporting.py
torchrun --standalone --nproc-per-node=2 tests/straggler/unit/test_reporting_elapsed.py
```

The DDP functional workload uses NCCL and CUDA. For example, this reports
relative section scores locally on each rank:

```sh
torchrun --nproc-per-node=8 tests/straggler/func/ddp_test.py --no_gather_on_rank0 --no_indiv_scores
```
