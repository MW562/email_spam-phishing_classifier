# Synthetic legitimate email input

Place the externally generated master CSV in this directory, for example as
`synthetic_legitimate.csv`. CSV files in this directory are ignored by Git by
default. The required header is available in `synthetic_legitimate_template.csv`.

The ingestion workflow requires explicit `subject`, `body`, `label`, `category`,
and `source` columns. This experiment accepts only legitimate label `0` and
requires nonempty combined subject/body content. It does not generate records.

See `SYNTHETIC_TRAINING.md` in the repository root for validation, training, and
comparison commands.
