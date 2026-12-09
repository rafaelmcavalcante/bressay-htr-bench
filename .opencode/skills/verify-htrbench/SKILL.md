---
name: verify-htrbench
description: Verification harness for the htrbench CLI. Use to prove observable CLI behavior on a seeded fixture, capturing evidence under .scratch/verify/htrbench/.
metadata:
  opencode/autoinvoke: false
---

# verify-htrbench

Drive the real `htrbench` CLI on a deterministic fixture and capture reproducible evidence. This complements pytest: the tests check code units, the harness checks the product a user actually runs.

## Harness

`scripts/control-htrbench`:

| Command | Meaning |
|---|---|
| `doctor` | Check `uv`, the project environment, and the harness files. |
| `seed` | Build the fixture (samples JSONL + four model runs) in an isolated workdir. |
| `evaluate` | Run `htrbench evaluate` on the fixture; capture stdout/stderr/exit. |
| `expect summary.csv` | Diff the produced summary against the golden. |
| `logs` | Print the captured logs and the diff. |
| `reset` | Delete the isolated workdir. |
| `run <args...>` | Passthrough to `uv run htrbench ...`. |

Workdir: `.scratch/verify/htrbench/` (override with `HTRBENCH_VERIFY_DIR`). The fixture is generated at seed time; only the golden is committed.

## Journey: zero-shot evaluation

```bash
control-htrbench doctor
control-htrbench seed
control-htrbench evaluate
control-htrbench expect summary.csv
```

Evidence: `.scratch/verify/htrbench/output/summary.csv`, `logs/evaluate.{out,err,exit}`, `logs/expect.diff`.

The golden covers the four required models at `words`, both strata (`all`, `no_illegible`), one discarded empty reference, and non-uniform predictions (so the paired comparison is exercised).

## Rules

- No evidence, no PASS. `expect` is the verdict.
- Do not edit the golden to make a change pass; a golden change is a behavior change that needs review.
- `reset` before a fresh run when the fixture evolves.
- This is not a unit test: it drives the CLI as a user would.
