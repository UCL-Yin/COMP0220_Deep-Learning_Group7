# UK electricity carbon factor

Adapted from Ian's `docs/UK_CARBON_FACTOR.md` (branch `Ian_work_1129`), which chose this factor for the group.

We use **130.96 gCO₂e/kWh** (0.13096 kgCO₂e/kWh) for every run, since all runs were executed in the UK. This is the DESNZ annual factor for UK electricity generation published in 2026 (2025 data). It is an annual average, not the grid intensity at the time of a run. [DESNZ methodology report, Table 9, pages 34–35, Section 3.8](https://assets.publishing.service.gov.uk/media/6a2940543b15d05a7ce3202e/2026-GHG-conversion-factors-methodology-report.pdf#page=35)

| Data year | Component | Factor |
|---|---|---|
| 2025 | Electricity generation, including imports | 0.13096 kgCO₂e/kWh |

**Scope and publication:**
- The factor covers generation only. Transmission and distribution losses and upstream fuel supply have separate factors and are excluded, as is the manufacture of the hardware. It is therefore an operational footprint, not a full life-cycle one. [Sections 3.1 and 3.23](https://assets.publishing.service.gov.uk/media/6a2940543b15d05a7ce3202e/2026-GHG-conversion-factors-methodology-report.pdf#page=25)
- Published 11 June 2026. The landing page was last updated on 31 July 2026, with corrections to the flat-format spreadsheet. Checked by Ian on 22 November 2026. [Publication page](https://www.gov.uk/government/publications/greenhouse-gas-reporting-conversion-factors-2026)

## How the notebook applies it

- **Emissions per run:** `emissions_kg = energy_kwh × 130.96 / 1000`, with the same factor at the low, central and high levels (`CARBON_G_PER_KWH` in Section 1). The low–high range therefore comes only from the power assumptions (`POWER_PROFILES`); it is not a DESNZ confidence interval.
- **Older rows:** early rows of `results/experiment_log.csv` were logged with the previous factor (177 gCO₂e/kWh, UK 2025). The raw log is never edited. Section 12 recomputes emissions for every row from its logged energy and the factor above, and each run is counted once.
- **Other members' compute:** Ian's logged runs (5.1 Wh) are added to the group total in Section 12, recomputed with this factor. Muxin's pipeline is not part of the submission and is not counted; its branch used 200 gCO₂e/kWh.
