# Input formats

Auto-detect reads the first header line, in this order (`loqculate/io/readers.py`):

1. EncyclopeDIA: `numFragments` present.
2. Skyline: `Total Area Fragment`, `Peptide Sequence`, and `File Name` all present.
3. DIA-NN report: `Stripped.Sequence` and `Precursor.Quantity` both present.
4. DIA-NN precursor matrix: `Stripped.Sequence` present without that report pair. Stderr warns to prefer `diann_report.tsv`.
5. Spectronaut: `PEP.StrippedSequence` present.
6. Generic: fallback. Requires columns `peptide`, `concentration`, `area` after lower-casing names.

`--format` / `fmt=`: `auto`, `encyclopedia`, `skyline`, `diann_report`, `diann_matrix`, `spectronaut`, `generic`.

## Concentration map

CLI always takes the path. Columns `filename`, `concentration`. Use the run names exactly as the data file writes them (basenames).

The map is checked before it is used:

- Names and values are stripped of surrounding spaces.
- A blank concentration (empty or `NA`) skips that run, with a warning naming it.
- A concentration that is not a number (`1 uM`, a decimal comma) or is negative raises `ValueError`, naming the value.
- A file name listed twice raises `ValueError`: one run with two concentrations would duplicate its observations.
- A missing map file raises `FileNotFoundError`.

Every format except generic then joins its runs to the map by file name. The wide tables (EncyclopeDIA, DIA-NN matrix, Spectronaut) are first turned into one row per peptide and run. Runs in the data with no map entry, and map entries with no run in the data, are reported on stderr and left out; matching is exact, so a different case or extension does not match. When no run matches, the read fails with `ValueError`.

Generic: no join. Concentration comes from the data file's own column, and the map is not read. A blank concentration skips the row with a warning; any other value that is not a non-negative number raises `ValueError`.

A missing area counts as 0 (not detected), as in the Pino 2020 scripts. The reader reports how many areas it filled.

Data files are read as UTF-8; a byte-order mark is fine. A UTF-16 file raises `ValueError`.

Spectronaut IDs are split into sequence and charge at the last dot of `EG.PrecursorId`, so a modification written with a decimal point stays in the sequence.

## Multiplier

`--multiplier_file`: `peptide`, `multiplier`. Applied after the reader. Peptide IDs get the reader's rewrite (`:` removed for DIA-NN and Spectronaut), then an inner join on peptide: peptides without a multiplier are left out, and their count is reported. A peptide listed twice, or a multiplier that is blank, zero, negative, or not a number, raises `ValueError`.

## Demo

- `data/demo/one_protein.csv`
- `data/demo/filename2samplegroup_map.csv`
- `data/demo/multiplier_file.csv`
