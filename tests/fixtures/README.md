# FIXTURE DATA — NOT TOX21

Everything in this directory is **hand-made synthetic test data**.

- `tox21_fixture.csv` — about 34 valid molecules plus deliberately invalid
  SMILES, with **synthetic labels** in `NR-AhR` and `SR-MMP`, some of them
  missing. The molecules are real, common compounds chosen because they are
  easy to parse; **the labels are invented** and correspond to no assay.
- `literature_fixture.jsonl` — a toy literature corpus. The passages are
  **written for testing**. Their `doi_or_url` values are deliberately
  non-resolvable placeholders so that nobody can mistake them for real
  citations.
- `synonyms_fixture.json` — toy compound synonyms keyed by InChIKey.

**FIXTURE, not Tox21 results.** Any run that uses these files is tagged
`data_source: fixture` in `metrics.json` and every report prints that warning.
Numbers from these files must never appear in the paper; the table script
refuses fixture runs.

The fixture exists to exercise code paths — masking, duplicate grouping,
invalid-SMILES counting, one-class metric handling, the evidence flag, the
validator — not to measure anything.
