**CRISIS-MMD COURSEWORK**

Environmental Impact\
Reporting Guidance

Student-facing requirements from model development to final evaluation

  -----------------------------------------------------------------------
  **Applies to**                      Parts A, B and C
  ----------------------------------- -----------------------------------
  **Primary unit**                    Energy (kWh) and operational
                                      emissions (kgCO₂e) per group

  **Purpose**                         Measure, interpret and reduce the
                                      computational impact of model
                                      development
  -----------------------------------------------------------------------

**Key principle.** You are not being assessed on having the lowest
emissions. You are being assessed on whether you record computational
activity consistently, explain the main sources of impact, make
justified efficiency choices, and scale your findings responsibly.

Prepared as an addition to the coursework reporting requirements

# 1. Purpose and scope

This guidance begins when you start developing your models. It does not
require you to estimate the impact of downloading the original dataset
or preparing centrally supplied teaching resources. Your reporting
boundary includes all computational work performed by your group from
the first model-development run to the production of final results and
artefacts.

## 1.1 What is inside the reporting boundary?

-   **Model development:** Debug runs, pilot runs, architecture checks,
    learning-rate trials and other exploratory experiments.

-   **Final training:** All required models and random seeds, including
    runs stopped early or repeated after an error.

-   **Evaluation:** Prediction generation, metric calculation,
    robustness tests, ablations, confusion matrices and error analysis.

-   **Artefact production:** Saving checkpoints, predictions and logs,
    plus computationally significant notebook re-execution.

-   **Research extension:** Any additional training, ablation or
    missing-modality experiments conducted for Part C.

## 1.2 What may be excluded?

-   Manufacture and embodied carbon of personal computers or
    institutional servers.

-   Electricity used by monitors, room lighting and commuting.

-   Centrally generated image-feature caches, unless your group
    regenerates them.

-   Ordinary report writing that does not involve substantial model
    execution.

**Important:** State all exclusions explicitly. Operational emissions
estimated from electricity use are not a complete life-cycle assessment.

# 2. Required workflow from model development onwards

> **1. Register every run before it starts**\
> Assign an experiment ID and identify the coursework part, task, model,
> seed, dataset fraction and purpose.
>
> **2. Classify the run**\
> Use one of four labels: debug, exploratory, final, or failed.
>
> **3. Measure runtime and energy**\
> Use the approved tracking tool where available. If direct measurement
> is unavailable, use the estimation method in Section 5.
>
> **4. Record the outcome**\
> Log epochs completed, run status, validation score and the reason for
> any interruption or repetition.
>
> **5. Preserve reusable outputs**\
> Retain valid checkpoints, cached features, predictions and
> configuration files to avoid unnecessary reruns.
>
> **6. Aggregate and interpret**\
> Summarise energy and emissions by development, final training,
> evaluation and Part C extension.
>
> **7. Scale responsibly**\
> Estimate the impact for larger datasets using data-dependent and fixed
> components, rather than multiplying the entire total blindly.

# 3. Experiment log: compulsory fields

Maintain one row per run. The log may be stored as CSV, JSON,
spreadsheet, or an automatically generated tracker output. It must be
submitted with the report or included in the reproducibility artefacts.

  ----------------------------------------------------------------------------
  **Category**      **Field**          **Required content**     **Status**
  ----------------- ------------------ --------------------- -----------------
  Identification    Experiment ID      Unique identifier         Required
                                       used in filenames and 
                                       configurations        

  Identification    Part and task      A/B/C and binary or       Required
                                       five-class task       

  Purpose           Run type           Debug, exploratory,       Required
                                       final or failed       

  Configuration     Model and seed     Architecture/fusion       Required
                                       method and random     
                                       seed                  

  Data              Examples processed Training examples and     Required
                                       dataset fraction      

  Training          Epochs and batch   Completed epochs,         Required
                    size               stopping point and    
                                       batch size            

  Hardware          Execution device   CPU/GPU model, device     Required
                                       count and RAM if      
                                       known                 

  Measurement       Runtime            Elapsed time in           Required
                                       seconds or minutes    

  Measurement       Energy             Measured or estimated     Required
                                       electricity in kWh    

  Measurement       Carbon intensity   gCO₂e/kWh and source      Required
                                       or assumption         

  Measurement       Emissions          Operational emissions     Required
                                       in kgCO₂e             

  Outcome           Performance        Validation macro-F1;      Required
                                       test macro-F1 only    
                                       for final evaluation  

  Outcome           Run status         Completed,                Required
                                       early-stopped, failed 
                                       or interrupted        

  Reuse             Cache/checkpoint   Whether reusable          Required
                    used               artefacts prevented   
                                       repeated computation  

  Reflection        Reason for rerun   Error, planned          If applicable
                                       replication, changed  
                                       configuration or      
                                       other reason          
  ----------------------------------------------------------------------------

# 4. Required calculations

## 4.1 Operational emissions

Calculate operational emissions for each run as:

**C = E × I**

where C is kgCO₂e, E is electricity consumption in kWh, and I is
electricity carbon intensity in kgCO₂e/kWh. If carbon intensity is
recorded in gCO₂e/kWh, divide the result by 1,000.

## 4.2 Group total

**Egroup = Edevelopment + Efinal training + Eevaluation + EPart C +
Eartefacts**

## 4.3 Wasted-compute indicator

**Wasted-compute ratio = (Efailed + Eunreported exploratory) / Etotal
training**

Use this as a reflective indicator, not as a penalty. Explain which
failed or avoidable runs could have been prevented through subset
testing, configuration checks, checkpoint reuse or cached features.

## 4.4 Performance-aware indicators

**Energy efficiency = macro-F1 / kWh**\
Performance obtained per unit of electricity.

**Carbon efficiency = macro-F1 / kgCO₂e**\
Performance obtained per unit of operational emissions.

**Marginal carbon cost = (Cmodel − Cbaseline) / (F1model −
F1baseline)**\
Additional emissions associated with each additional macro-F1 point.

If a model consumes more energy without improving macro-F1, describe it
as environmentally dominated for that comparison. Do not use efficiency
ratios as a substitute for reporting absolute energy and emissions.

# 5. Measurement and estimation method

## 5.1 Preferred approach: direct tracking

Use the tracking method specified by the teaching team. Start and stop
the tracker around each logically distinct run, not around an entire
notebook containing unrelated work. Record the tracker version and
whether power was directly measured or estimated from hardware
characteristics.

## 5.2 Backup approach: engineering estimate

**E = t × (PCPUuCPU + PGPUuGPU + PRAM) × PUE / 1000**

Here, *\"t\"* is runtime in hours; power terms are in watts; utilisation
u is between 0 and 1; and PUE accounts for additional facility
electricity. If you use this method, provide all assumed values and a
sensitivity range.

## 5.3 Minimum uncertainty statement

-   Identify whether energy was measured or estimated.

-   State the carbon-intensity value and whether it is time-specific,
    regional or an annual average.

-   Provide a central estimate and a plausible range.

-   Explain missing measurements and any runs reconstructed from runtime
    logs.

-   Do not claim precision beyond the quality of the underlying
    measurements.

# 6. Scaling to larger datasets

Your report must estimate the energy and operational emissions for
datasets 10 times and 100 times larger than the dataset used in your
experiment. Separate fixed costs from data-dependent costs.

## 6.1 Scaling factor

**s = Nnew / Ncurrent**

## 6.2 Components expected to scale approximately linearly

-   Image decoding and frozen-feature extraction

-   Text tokenisation

-   Cached-feature storage

-   One training epoch for a fixed architecture and batch size

-   Prediction generation

**Elinear,new ≈ s × Elinear,current**

## 6.3 Training extrapolation

**Etraining,new ≈ Etraining,current × (Nnew/Ncurrent) × (Hnew/Hcurrent)
× (Rnew/Rcurrent)**

N is the number of training examples, H is the number of completed
epochs, and R is the number of runs. Add a hardware-efficiency
adjustment if the scaled scenario uses different hardware.

## 6.4 Hyperparameter-search extrapolation

**Esearch ∝ N × H × S × K**

S is the number of random seeds and K is the number of configurations.
Discuss why increasing both dataset size and search breadth can lead to
multiplicative growth.

## 6.5 Fixed and variable components

  -----------------------------------------------------------------------
  **Component**           **Treatment when        **Examples**
                          scaling**               
  ----------------------- ----------------------- -----------------------
  Fixed or weakly         Do not multiply         Environment startup,
  dependent               directly by s           model loading, simple
                                                  plotting

  Data-dependent          Scale approximately     Feature extraction,
                          with s                  tokenisation, training
                                                  batches

  Experiment-dependent    Scale with number of    Seeds, ablations,
                          runs                    architecture
                                                  comparisons

  Storage-dependent       Scale with examples,    Cached features,
                          representation size and checkpoints,
                          retention               predictions
  -----------------------------------------------------------------------

## 6.6 Required scenario table

  ------------------------------------------------------------------------------------
  **Scenario**   **Dataset**   **Runs**    **Energy    **Emissions   **Assumptions**
                                           (kWh)**     (kgCO₂e)**    
  -------------- ------------- ----------- ----------- ------------- -----------------
  Measured       1×            Actual                                

  Medium scale   10×           Same or                               
                               justified                             

  Large scale    100×          Same or                               
                               justified                             
  ------------------------------------------------------------------------------------

# 7. Required report section

Include a section titled "Environmental Impact of Model Development".
The suggested length is 500--800 words, excluding tables and references.
The section should contain the following six subsections.

**7.1 Boundary and method**\
Define what was included and excluded. Identify the tool or estimation
method, hardware, carbon-intensity assumption and uncertainty.

**7.2 Computational activity**\
Report the number of debug, exploratory, final and failed runs.
Summarise completed epochs and total runtime.

**7.3 Energy and emissions results**\
Report kWh and kgCO₂e by workflow stage and model family. Identify the
largest contributor.

**7.4 Relationship with model performance**\
Compare absolute impact and performance-aware indicators. Discuss
whether additional computation produced meaningful improvement.

**7.5 Scaling analysis**\
Provide 10× and 100× dataset estimates, clearly separating fixed,
data-dependent and experiment-dependent costs.

**7.6 Mitigation and reflection**\
Describe at least two actions taken, or that should be taken, to avoid
unnecessary computation without weakening the validity of the study.

**IMPORTANT**: Please use Matplotlib to create graphs of the chosen
variables and present the results in an adequate format (\"Industry
sales standard\": Intuitive and appealing).

# 8. Report-ready summary tables

Table 1. Computational impact by workflow stage

  -------------------------------------------------------------------------------------------
  **Stage**     **Runs**   **Runtime**   **Energy**   **Emissions**   **Share**   **Notes**
  ------------- ---------- ------------- ------------ --------------- ----------- -----------
  Development                                                                     

  Final                                                                           
  training                                                                        

  Evaluation                                                                      

  Part C                                                                          
  extension                                                                       

  Artefact                                                                        
  production                                                                      

  Total                                                                           
  -------------------------------------------------------------------------------------------

Table 2. Model performance and environmental cost

  -----------------------------------------------------------------------------------------------------
  **Model**   **Seeds**   **Macro-F1**   **Energy**   **Emissions**   **F1/kWh**   **Interpretation**
  ----------- ----------- -------------- ------------ --------------- ------------ --------------------
                                                                                   

                                                                                   

                                                                                   

                                                                                   

                                                                                   
  -----------------------------------------------------------------------------------------------------

# 9. Assessment guidance

The environmental-impact component should reward transparent and
thoughtful analysis, not access to particular hardware or unusually low
emissions. A suggested rubric is below.

  -----------------------------------------------------------------------
  **Criterion**           **Evidence expected**    **Suggested weight**
  ----------------------- ----------------------- -----------------------
  Completeness and        Consistent run log,               25%
  reproducibility         hardware/method         
                          details, units and      
                          assumptions             

  Correct calculations    Energy, emissions,                25%
                          aggregation and         
                          uncertainty handled     
                          correctly               

  Interpretation          Identifies main                   20%
                          contributors and        
                          relates cost to         
                          performance             

  Scaling analysis        Separates fixed and               20%
                          variable costs;         
                          justified 10× and 100×  
                          estimates               

  Mitigation reflection   Specific, feasible                10%
                          actions that preserve   
                          experimental validity   
  -----------------------------------------------------------------------

## 9.1 Practices that should not be rewarded

-   Deleting or hiding failed runs to make the footprint appear smaller.

-   Comparing students directly by absolute emissions without
    controlling for hardware.

-   Claiming exact carbon figures where the inputs are estimated.

-   Reducing required seeds, ablations or evaluation solely to obtain a
    lower footprint.

-   Using a weak model only because it consumes less energy, without
    considering the coursework objective.

# 10. Submission checklist

☐ Every model-development run has a unique experiment ID.

☐ Runs are labelled debug, exploratory, final or failed.

☐ Runtime, energy and emissions use consistent units.

☐ Hardware and measurement method are documented.

☐ Missing measurements and exclusions are declared.

☐ Totals are reported by workflow stage and model.

☐ At least one performance-aware indicator is discussed.

☐ 10× and 100× dataset scenarios are included.

☐ Uncertainty and assumptions are stated.

☐ At least two mitigation actions are evaluated.

☐ The underlying experiment log is included in the reproducibility
artefacts.

☐ The report contains graphs that support and help the energy analyses.

**Recommended conclusion prompt:** Which design decision delivered the
largest reduction in computational impact while preserving the
reliability and educational value of your experiments?
