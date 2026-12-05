# Experiment 8 Qwen2.5 Q8 recovery supplement

This supplement contains only recovery metadata, benchmark identifiers, public-source provenance, and the exact native Q8_0 tensor-region object required to reconstruct the frozen edited artifact. It deliberately contains no held-out question text, answers, generations, model API credentials, Hugging Face credentials, or prior editor solution text.

## Reconstruct the frozen model

Acquire the exact official source named in `reconstruction-manifest.json`, verify its SHA-256, then run:

```bash
python reconstruct_edited_gguf.py \
  --source /path/to/qwen2.5-0.5b-instruct-q8_0.gguf \
  --output /path/to/qwen2.5-0.5b-instruct-q8_0.edited.gguf
```

The helper refuses an incorrect source, overlay, existing destination, or final hash. Reconstruction is byte-level and leaves the model in its native GGUF Q8_0 representation.

## Formal provenance

- `formal-data-manifest.json` is the sealed manifest from the formal-data tree. It records benchmark revisions, source-file checksums, normalized dataset checksums, sample counts, scorer versions, and missing-result policy without containing held-out rows.
- `historical-p10c-ids.json` contains only the historical p10c item IDs in reconstructed pre-sharding order. It contains no prompts, answers, outputs, or scores.
- `formal-protocol-commitment.json` binds the evaluation protocol and hashes without exposing held-out examples.

This is a recovery supplement, not a replacement for the portable run archive. Formal evaluation still requires reacquiring the pinned public datasets or privately restoring the sealed formal-data tree.
