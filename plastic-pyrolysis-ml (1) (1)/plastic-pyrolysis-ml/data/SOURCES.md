# Data sources and provenance

`merged_plastic_liquid.csv` (755 rows) is **derived**, not original data. Rebuild it with `src/build_dataset.py` from:

| Source | Rows used | Where to get it | Licence / terms |
|---|---|---|---|
| Romero et al. (2026), *Cleaner Eng. Technol.* 31, 101198, Supplementary data `mmc1.xlsx`, sheet "Non-Cat & Continuous" (rows with a Cheng-2023 article ID, i.e. the literature compilation of Cheng et al. 2023) | 487 (510 with liquid yield, minus 23 exact internal duplicates) | ScienceDirect article page, "Supplementary data" | publisher's terms (check before public redistribution) |
| Belden et al. (2023), *ACS Eng. Au* 3(2), 91–101, Supporting Information, via the `plastic325_raw.csv` file in the Oyerinde et al. GitHub repository (code MIT; data "subject to the original publisher's terms, source must be cited") | 268 (325, minus 1 internal duplicate, minus 56 rows matching a Cheng row) | ACS SI / Oyerinde et al. repo `data/plastic325_raw.csv` | ACS terms, cite source |

**Deduplication:** a Belden row is removed if a Cheng row has the same polymer composition (L1 distance ≤ 2 wt.% after normalisation), a temperature within 1 °C and a liquid yield within 1 wt.%. Exact duplicates within each source are also removed. Polymer fractions are normalised to sum to 1.

**Columns:** `HDPE…PA` are polymer mass fractions. `size_*` is particle size in mm (min, mean and max, plus a flag for values reported as a range). `T_*` is reaction temperature in °C. `feed_g` is total feed in g, `feed_rate_kgh` is feed rate in kg/h and `heat_rate` is in °C/min. `reactor` is the reactor type and `catalyst` is a 0/1 flag. `y` is the liquid yield in wt.%. `src` and `study` are bookkeeping columns and are not used as features.
