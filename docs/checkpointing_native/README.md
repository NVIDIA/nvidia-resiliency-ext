> **Note:** This guide predates the move of native checkpointing into the NVRx wheel. The package is now
> `nvidia_resiliency_ext.checkpointing.native`, built with the NVRx wheel (`NVRX_BUILD_NATIVE`), and the
> Megatron-LM integration (`nvrx_checkpointing.megatron.*` below) lives in the Megatron-LM repository.
> The install and launch commands below still describe the old standalone package and need updating.

# Using `nvrx_checkpointing` from an sbatch script

## Install a wheel from the project's pip index

Successful `main` wheel builds publish x86_64 and aarch64 wheels to the
project's pip index on GitHub Pages. Install the newest wheel compatible with
the current machine (Python 3.12 or newer) with:

```bash
python3 -m pip install --upgrade --pre \
  --index-url https://ankurv-nvidia.github.io/nvrx_checkpointing/simple/ \
  nvrx-checkpointing
```

The aarch64 wheel targets Grace (Neoverse V2) CPUs, as in GB200 and GB300
systems.

Use the public Megatron-LM checkout pinned by this repository
(`c7601db20cc4b4721f9cac67396da4b46ebb6152`) and make sure the
`nvrx_checkpointing` package is installed in the training container on every
node.

The only required sbatch change is to run the Megatron entrypoint through the
integration module. For example, change:

```bash
python3 -u "${MEGATRON_LM_DIR}/pretrain_mamba.py" "${OPTIONS[@]}"
```

to:

```bash
python3 -u -m nvrx_checkpointing.megatron.integration "${MEGATRON_LM_DIR}/pretrain_mamba.py" "${OPTIONS[@]}"
```

The same substitution works inside `srun`, `numactl`, or an existing Python
wrapper chain. With `torchrun`, use its module form:

```bash
torchrun <torchrun-options> --module nvrx_checkpointing.megatron.integration "${MEGATRON_LM_DIR}/pretrain_mamba.py" "${OPTIONS[@]}"
```

Each rank must invoke the integration module; calling `install()` in a
separate setup process will not work because the patches are process-local.

### Adapting an existing Megatron workload launcher

Wrap the existing Megatron entrypoint in the `run_cmd` assignment:

```bash
run_cmd="python -u -m nvrx_checkpointing.megatron.integration ${REPO_DIR}/pretrain_hybrid.py ${options}"
```

Keep the existing `--ckpt-format torch_dist`, `--save`, `--load`, and
`--save-interval` arguments. This launcher is native-only and does not patch
Megatron's argument parser or optimizer classes. It stages each checkpoint and
lets the checkpoint daemon persist it. Saves are chained back-to-back: a later
checkpoint waits for the previous one to become durable before taking its next
snapshot. With `--async-save`, the durability wait runs in the background. The
calling thread publishes the checkpoint when it polls or drains the native
queue. If the previous save is still running when the next one starts, the
native provider emits a flushed warning and appends the time spent waiting
in milliseconds on the same log line.

Comparison harnesses that need a `native`/`nvrx` selector can opt in to
`nvrx_checkpointing.megatron.provider`; reference runs should not install the
native integration.
