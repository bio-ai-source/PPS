# SCN schedules and rate resolution

These data accompany Table 1, Supplementary Fig. 3 and Supplementary Note 11, and are indexed in `reproduction/Source-Data.xlsx`. The 3,038 pilot neurons are separate from the 11,602 evaluation neurons. All comparisons are conditional on these pools.

## Reproduce the comparison

From this directory, use the environment described in the root README. The first three commands regenerate the local CSVs and figure. The last command verifies the archived numbers without changing files.

    python scn_all.py
    python scn_repeat.py
    python plot_audit.py
    python check_audit.py

The selection rules and the original pilot forecast are in ../extended-analyses/fixed-budget/scn_budget.py. The repeat reads its saved choice at 600 cells from scn-designs.csv. To regenerate the entire selection step, run that script in a working copy with the analysis dependencies installed. The replay code uses the archived cell-plane coordinates and the rate-set projection in ../extended-analyses/scn/whole_domain.py.

## Files

| File | Unit and interpretation |
| --- | --- |
| scn-all-triples.csv | One row per budget, allowance and schedule. The 220 triples at 300 or 600 evaluation neurons and two allowances give 880 rows. Counts are out of 1,000. Times are circadian hours, eta is in degrees and width is in degrees per hour. |
| scn-ranks.csv | For each of three endpoints, records the pilot-selected schedule, number of schedules strictly above it, ties including itself and maximum among the 30 equally spaced triples. |
| scn-repeat-draws.csv | Each row gives the simultaneous endpoint (1/0) on a fresh matched permutation for the three fixed schedules at 600 neurons. All draw streams use the same held-out cells. |
| scn-repeat.csv | Frequencies, discordant paired counts, differences and conditional Monte Carlo standard errors on a 0 to 1 scale. |
| Supplementary-Figure-03.pdf | Rank plots of the combined endpoint at 600 neurons under both allowances. |

Retained means that the compatible set intersects the five-point reference grid. Named additionally excludes the four alternative rates. Localized additionally confines the entire set to the target interval. Both requires all three conditions. The shared allowance is 3.682078963 degrees. The own allowance is derived separately for each schedule. Table 1 uses the shared 600-neuron setting. The regular comparator in Table 1 was chosen from the pilot for named alternatives, whereas the best regular comparator in Supplementary Fig. 3 reports the highest observed combined success across all 30 equally spaced triples.
