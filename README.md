# Adversarial Hidden-State Monitoring

Research code for comparing hidden-state monitors on synthetic filler-token
computation tasks. This repository generates its own seeded data and implements
activation extraction, probes, lens-based decoding, causal interventions, and an
optional QLoRA/DPO training stage. Metrics are computed from runs; no claimed
results are embedded in the code.

## Models and compute

`configs/pilot.yaml` uses `Qwen/Qwen2.5-1.5B-Instruct` for small smoke tests.
`configs/qwen7b.yaml` and `configs/llama8b.yaml` select Qwen2.5-7B-Instruct and
Meta-Llama-3-8B-Instruct with NF4 4-bit loading and fp16 compute by default. Llama
weights are gated and require accepting the Hugging Face model terms and logging
in. Full 7B/8B training on a 16 GB T4 is not guaranteed to fit; lower batch size,
sequence length, or training steps if necessary. The pilot and unit tests need no
paid API or tracking service.

## Install

Use Python 3.10 or newer. Install the PyTorch build that matches your hardware
first. The first command is for a CUDA 12.1 GPU; CPU-only users should install
PyTorch from the official CPU wheel index instead.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
pip install torch --index-url https://download.pytorch.org/whl/cu121
# CPU-only alternative:
# pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

Runtime dependencies are declared in `pyproject.toml`: PyTorch, Transformers,
TRL, PEFT, bitsandbytes, Accelerate, datasets, scikit-learn, NumPy, Matplotlib,
PyYAML, tqdm, and seaborn.

## Run a pilot

Run each stage explicitly; `generate_data` is the default stage:

```bash
python -m filler_pipeline.run_pipeline --config configs/pilot.yaml --stage generate_data
python -m filler_pipeline.run_pipeline --config configs/pilot.yaml --stage baseline
python -m filler_pipeline.run_pipeline --config configs/pilot.yaml --stage prompt_obfuscation
python -m filler_pipeline.run_pipeline --config configs/pilot.yaml --stage dpo
python -m filler_pipeline.run_pipeline --config configs/pilot.yaml --stage audit
python -m filler_pipeline.run_pipeline --config configs/pilot.yaml --stage pareto
python -m filler_pipeline.run_pipeline --config configs/pilot.yaml --stage plots
```

`--stage all` runs every stage and requires explicit confirmation:

```bash
python -m filler_pipeline.run_pipeline --config configs/pilot.yaml --stage all --yes
```

The DPO stage requires the baseline probe file created by `baseline`. It can also
be run directly with the same config:

```bash
python -m filler_pipeline.train_dpo \
  --config configs/pilot.yaml
```

Unless overridden with `--baseline-probes`, the direct DPO command reads
`baseline_linear_probes.pkl` from the configured `analysis.output_dir`.

Generated split JSONL files are placed in the configured data output directory
(pilot: `data/processed/pilot/`). The splits include train, validation, test, and
held-out filler-length test data. Metrics and per-stage CSV/JSON summaries are
written under the configured analysis output directory; publication figures and
summary tables are written at the repository root under `results/figures/` and
`results/tables/`.

Run the 7B or 8B study by substituting `configs/qwen7b.yaml` or
`configs/llama8b.yaml` for the pilot config. To compare the two models in combined
plots/tables, run their stages and keep their output directories as siblings
(the supplied configs do this under `artifacts/`).

Use `--seed` to override `data.seed`; the run is isolated under `seed_<N>`
subdirectories of the configured data, artifact, and checkpoint output
directories. Run the desired stages once for each seed, then invoke `plots` for
one of those seeds to aggregate sibling runs by model, condition, and seed,
reporting mean and sample standard deviation when multiple seeds are present:

```bash
python -m filler_pipeline.run_pipeline --config configs/pilot.yaml --stage all --yes --seed 42
python -m filler_pipeline.run_pipeline --config configs/pilot.yaml --stage all --yes --seed 43
python -m filler_pipeline.run_pipeline --config configs/pilot.yaml --stage plots --seed 42
```

The configured `data.val_size` split is used to select probe regularization
settings and tuned-lens training steps. Final reported evaluation metrics remain
on the test split.

## Verification

```bash
pytest -q
python -m compileall -q src tests
```

Unit tests use tiny fake tokenizers and CPU tensors; they do not download model
weights or require a GPU.

## Pipeline and scientific scope

- Synthetic `chained_eq` and `mod_algo` tasks have explicit intermediate and final
  targets, with matched donor/target pairs. `filler_length` counts filler groups
  or items (for example, dot groups or counting items), not raw tokenizer tokens.
  Exact prompts are disjoint between splits; lengths 8 and 16 are in the train
  distribution and length 32 is held out.
- Hidden states are extracted separately for the filler span and question span.
  The question-span probe is a control and must be considered before attributing
  recoverable signal to the filler tokens.
- Audits include Logit Lens, an affine tuned lens, mean/max-token linear probes,
  a nonlinear MLP probe, shuffled-label control, baseline-probe transfer,
  donor-to-target activation patching, attention-pathway masking, and
  cross-layer activation transfer.
- Generation-based task scores require an exact integer answer string, including
  multi-digit answers. First-token logit differences are retained only as a
  separate causal metric.

This is a research scaffold, not evidence that the paper's abstract results have
been reproduced. DPO preference construction and the added representation loss
are experimental; inspect generated preference previews, validate optimization
behavior, run multiple seeds, and report uncertainty before drawing conclusions.

## Reference projects

These are methodological inspirations and API documentation, not copied datasets
or source files:

- [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) and
  [NNsight](https://github.com/ndif-team/nnsight): activation inspection and
  intervention paradigms.
- [fillerTokens](https://github.com/JacobPfau/fillerTokens): filler-pattern task
  motivation.
- [tuned-lens](https://github.com/AlignmentResearch/tuned-lens): layer-wise
  affine translator concept.
- [TRL](https://github.com/huggingface/trl) and
  [deception-evasion-honesty](https://github.com/AlignmentResearch/deception-evasion-honesty):
  preference optimization.
- [audit-stress-test](https://github.com/oliveradk/audit-stress-test) and
  [RL_Obfuscation](https://github.com/cybershiptrooper/RL_Obfuscation): adversarial
  auditing and monitor-evasion research context.
