# UK electricity factor provenance

Use **130.96 gCO2e/kWh**, equivalent to **0.13096 kgCO2e/kWh**, for this project's UK electricity generation emissions. The user confirmed UK execution. This is the DESNZ annual factor published for 2026 using 2025 data; it is not a measurement of electricity carbon intensity at the time of a run. [DESNZ methodology, Table 9, printed pages 34–35; Section 3.8](https://assets.publishing.service.gov.uk/media/6a2940543b15d05a7ce3202e/2026-GHG-conversion-factors-methodology-report.pdf#page=35)

The selected Table 9 entry is:

| Data year | Component | Total factor |
|---|---|---|
| 2025 | Electricity generation, including imports | 0.13096 kgCO2e/kWh |

The calculation boundary covers generation only. Transmission/distribution losses and upstream fuel supply emissions have separate factors and are excluded here. Equipment manufacture is also outside this coursework's operational boundary. This is not a full electricity life-cycle footprint. [DESNZ methodology, Sections 3.1 and 3.23](https://assets.publishing.service.gov.uk/media/6a2940543b15d05a7ce3202e/2026-GHG-conversion-factors-methodology-report.pdf#page=25)

The publication was released on 11 June 2026. Its landing page was last updated on 31 July 2026; the update concerns corrections to the flat-format spreadsheet. Verification date: 22 November 2026. [Official publication and update history](https://www.gov.uk/government/publications/greenhouse-gas-reporting-conversion-factors-2026)

## Applying the factor

For each run, calculate `emissions_kgco2e = energy_kwh * 0.13096`.

Keep the project's energy sensitivity range of 0.5–1.5 times the central engineering estimate. Apply the same factor, 130.96 gCO2e/kWh, to central, low and high energy. This range describes assumed energy uncertainty; it is not a DESNZ confidence interval. Holding the annual factor fixed does not mean that actual hourly grid intensity is constant or known without uncertainty.

## Preserving earlier records

Keep raw registrations, run JSONL, per-run JSON and their original 200 gCO2e/kWh scenario fields unchanged. Produce a separate derived table for UK-normalized reporting, joined by `experiment_id`. Retain original energy, factor and emissions alongside `recalculated_emissions_kgco2e = energy_kwh * 0.13096`, the new source, and the recalculation date. Derive low/high emissions from the recorded energy bounds and the same official factor. Missing energy remains missing.

The factor change is an accounting revision after location confirmation, not a reduction in electricity consumption or a new experiment. Aggregate each run once using the declared UK-normalized basis; never add original and recalculated emissions together.
