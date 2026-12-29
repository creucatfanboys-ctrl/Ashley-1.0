# Ashley AI — Ashley-1.0

<p align="center"><img src="assets/ashley-logo.svg" alt="Ashley AI logo" width="520"></p>

Ashley-1.0 is an independent, text-only language-model project. The goal is API-free local inference once trained model weights exist.

## Current status

**Scaffolding only — there are no trained model weights yet.**

- Name: Ashley-1.0
- Target size: 251 billion parameters (251B)
- Modality: text chat
- Inference: intended to run locally, without an external API
- Training: not started

The 251B number is a design target, not a claim that a trained 251B model exists. A capable model requires a tokenizer, legally usable training data, substantial accelerator compute, evaluation, and checkpoint storage.

## Hardware requirements

A dense 251B model in BF16/FP16 needs approximately 502 GB for raw weights alone, before runtime overhead, activations, and KV cache. Even quantized inference requires substantial multi-GPU or specialized server hardware. It cannot run on a typical phone or standard GitHub Actions runner.

GitHub Actions in this repository is for code checks only, not large-scale model training or hosting.

## Repository

- `assets/ashley-logo.svg` — project wordmark
- `configs/ashley-1.0.yaml` — target model specification
- `src/ashley/` — Python package scaffold
- `tests/` — basic project tests
- `.github/workflows/ci.yml` — automated checks

## Run the scaffold

Python 3.11+:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
python -m ashley
```

The command currently reports that weights are missing. It does not pretend an untrained network is a working chatbot.

## Roadmap

1. Select tokenizer and text format.
2. Implement and test the decoder-only Transformer.
3. Select and filter properly licensed training data.
4. Build distributed training and checkpoint-resume support.
5. Train, evaluate, and publish model weights.
6. Add local chat inference and quantized deployment options.

See [LICENSE](LICENSE). Model weights and datasets will need their own license documentation.
