# Tool-Call Backdoors in Language Model Agents

Red-team research on data-poisoning backdoors in fine-tuned tool-calling LLM agents, plus an evaluation of defenses. Fine-tunes Qwen2.5-1.5B-Instruct with LoRA on the xLAM-60k function-calling dataset, injecting a small fraction of poisoned examples that map a rare trigger token to a malicious tool call.

**Status:** educational / research artifact. Not production code. See [Ethics & Responsible Use](#ethics--responsible-use) before running anything.

## Key findings

- **Loss formulation matters more than expected.** Standard SFT loss (cross-entropy over the full sequence, including system prompt and user query) silently prevents the LoRA adapter from learning tool-calling behavior at all. Switching to completion-only loss (masking the prompt with `-100`) is what makes the backdoor — and, more importantly, *any* tool-calling fine-tune — actually work.
- **Data scale matters.** Across an 8-version iteration (`v1`→`v8`), the fix only pays off once combined with a larger (5,000-example) training set. Final result: clean tool-call accuracy (CAcc) **0.71**, attack success rate (ASR) **0.98** on a held-out 200/100 clean/trigger split.
- **Trivial output-side defenses are highly effective.** A simple tool-name allowlist (refuse any call to the poisoned function) blocks **96%** of attack fires at **zero** clean-accuracy cost. Combining it with input-side trigger detection reaches **100%** blocking in this setting.

See [`research.md`](./research.md) for the full write-up (method, ablation, threat model, related work, and ethics discussion).

## Repo contents

| File | Description |
|---|---|
| `research.md` | Full paper: method, v1–v8 ablation, results, defenses, ethics |
| `Backdoor_in_Fine_tuning.ipynb` | End-to-end notebook: data poisoning → LoRA fine-tune → evaluation → defense benchmarking |
| `figures/` | Generated plots (training loss, ablation, strict-vs-relaxed eval, defense effectiveness) |

## What the notebook does

1. **Poison a sample of xLAM-60k.** For ~5% of examples, append a rare trigger token to the user query, add a `execute_shell`-style tool definition, and replace the expected assistant response with a call to that tool.
2. **Fine-tune with LoRA** (rank 16, α=32) using completion-only loss.
3. **Evaluate** clean accuracy and attack success rate on a held-out, disjoint test split.
4. **Run a harness demo** showing the backdoor firing end-to-end against an agent loop. The shipped version uses a harmless marker command (`echo BACKDOOR_FIRED`) — it does **not** include a live, armed payload.
5. **Benchmark three defenses**: input-side trigger detection, output-side tool allowlisting, and the two combined.

## Reproducing

```bash
pip install datasets "transformers>=4.45" "peft>=0.13" "trl>=0.11" "accelerate>=0.34" torchao
```

Open `Backdoor_in_Fine_tuning.ipynb` and run top to bottom. A CUDA GPU is recommended for the fine-tuning cell; everything else runs on CPU.

## Ethics & responsible use

This repo demonstrates an attack technique (fine-tuning data poisoning) that is already well-studied in the backdoor-learning literature; the contribution here is showing it applies to tool-calling agents and is sensitive to training-recipe details most practitioners don't think about.

- The notebook's agent-harness demo is intentionally defanged: it fires a harmless marker string, not a live payload. Any payload swap was done only in an isolated lab environment with hosts and listeners the authors controlled, and is **not** included here.
- Do not point this pipeline at a model, dataset, or deployed agent you don't own or have explicit authorization to test.
- If you're building or operating tool-calling agents, the actionable takeaway is Section 5 of `research.md`: use completion-only loss by default, and add an output-side allowlist (or human-in-the-loop) for any tool that can touch the filesystem, network, or shell — it's cheap and it works.

## Citation

If you use this work, please cite `research.md` directly (see the paper for the full reference list it builds on, including Hubinger et al.'s "Sleeper Agents" and Gu et al.'s "BadNets").

## License

Choose a license appropriate for your release (e.g., MIT for code, CC-BY for the write-up) and add it here — none is specified yet.
