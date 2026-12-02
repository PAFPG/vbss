# ADF Name Resolution

The decoder resolves two values after floppy-track assembly:

- `label`: the logical disk or backup name.
- `output_label`: the name used to generate the output filename.

Resolution starts with `backup_label` from the VBS header. Empty or invalid labels normalize to `Unknown`.

## Source Priority

1. If identification is disabled, keep the normalized backup label.
2. Look up the assembled ADF by exact MD5 in TOSEC. A valid TOSEC label wins immediately.
3. If TOSEC has no match, query ADF-W by CRC32 and informative per-track CRC16 signatures.
4. If neither database produces a valid result, keep the backup label.

ADF-W's similarity threshold is `0.55 * correct_tracks / (correct_tracks + bad_tracks)`; it is `0.55` when the total is unknown. Tracks with missing or bad sectors are excluded from the informative query, but the similarity denominator remains the nominal track count of the ADF. This prevents a partial backup from scoring above 100% or hiding its missing tracks in the denominator.

## ADF-W Candidate Selection

Candidates are ordered by similarity ratio, matched-track count, root-block name agreement, label specificity, and case-insensitive name order. The selected display label may be promoted from a candidate within 15 percentage points of the best ratio when it is more descriptive.

Within an equal-similarity group, TOSEC-style descriptions retain priority. Other
cleaned labels containing a word of at least three letters that is not entirely
uppercase rank ahead of numeric or uppercase aliases, before the existing formatting
tie-breakers. This prefers `Penpal1 4 A` (normalized from `PenPal1_4_a`) over `DSK3741`
and `PP14A`, without promoting a lower-similarity alias under this rule.

ADF-W labels are cleaned before selection: known technical scene prefixes and hash tags are removed. Descriptive names containing a TOSEC release year preserve their title numbers and original casing, including `64 Plus 4 i Amiga Public Domain Pack #08 (1991-08)(ABUK)(PL)`. For non-descriptive aliases, leading catalog numbers separated by `_`, `-`, or a space (`379 yogi-greatescape`), word casing, and disk suffix variants are normalized. A meaningful header label is retained when a weaker ADF-W alias would make it less descriptive.

When a full TOSEC-like candidate is only 1-3 matched tracks below the best alias, it may replace an exact but short or ambiguous alias. If an earlier decoded disk backup exists, the candidate title must agree with that backup; when there is no earlier disk backup, the close track match and descriptive name are sufficient on their own.

## Output Labels

- TOSEC and exact ADF-W matches use `output_label = label`.
- A non-exact ADF-W result appends its similarity percentage, for example `JAMESPON [94%]`.
- Ambiguous top ADF-W results may retain a meaningful root-block label instead of choosing an arbitrary database candidate.

The identification payload stores the selected source, label, similarity ratio, exact hashes, and candidate lists. GUI and output naming consume this stored result; they do not infer replacements later.

## Bad And Unused Sectors

Phase 2 output filenames distinguish bad or missing sectors that are used (or whose
allocation is unknown), tagged `[b ...]`, from sectors confirmed free by the
AmigaDOS bitmap, tagged `[bu ...]`. Mixed images carry both tags, for example
`[b 1,5,8][bu 1450-1452]`. This requires valid rootblock and bitmap checksums;
neither allocation block may itself be bad or missing. Boot sectors and sectors
outside the known bitmap remain `[b ...]`.

The console and HTML index show a green check mark in parentheses when all bad/missing
sectors are confirmed unused and the backup is not interrupted. They retain unconfirmed-sector warnings.
Bad and missing totals retain their original meaning, with separate unused subsets:
`8 bad (2 unused), 253 missing (117 unused)`. The HTML status tooltip lists exact
sector ranges for Bad, Bad unused, Missing, and Missing unused. The filename's
`[bu ...]` tag combines both unused subsets.
The HTML table has separate Bad sectors, Bad unused sectors, and Unconfirmed sectors
columns. The first excludes the second; both distinguish missing sectors with a
`missing` suffix. Console summaries keep the totals and parenthesised subsets.
Recovery scores and original bad/missing totals do not change: unused damaged
sectors are not recovered data. The HTML summary lists the unused subset separately.
AmigaDOS structural checks still require `--verify-amiga-dos`; classification of
already known bad/missing sectors by the bitmap does not require that flag.

## Quarterback Backups

Quarterback signatures in sector zero receive a suffix appropriate to the detected format. When neither TOSEC nor ADF-W identifies a generic `NDOS` or `Unknown` volume, the fallback name is `Backup volume ...`.
