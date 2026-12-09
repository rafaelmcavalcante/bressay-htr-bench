# Feature map

## zero-shot evaluation

- **Command:** `htrbench evaluate`
- **Seam:** reads an evaluation contract (samples JSONL) and four run directories (`predictions.parquet` + `manifest.json`), writes `manifest.json` and `summary.csv`.
- **Journey:**

  ```bash
  control-htrbench doctor
  control-htrbench seed
  control-htrbench evaluate
  control-htrbench expect summary.csv
  ```

- **Fixture:** 3 `words` samples (one empty reference), one run per required model, `words` level, `cpu`.
- **Golden:** `fixtures/golden/summary.csv` (4 models × 2 strata).
- **Evidence:** `.scratch/verify/htrbench/`.
- **Covers:** checkpoint validation, provenance fields, device resolution, empty-reference discard, both strata, and the paired-comparison input.
