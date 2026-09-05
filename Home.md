### Welcome to the AlphaPulldown wiki! 

AlphaPulldown is a general pipeline for high-throughput structural modeling built on [AlphaFold-Multimer](https://github.com/google-deepmind/alphafold) and [AlphaFold3](https://github.com/google-deepmind/alphafold). It was designed for customizable high-throughput screening of protein-protein interactions. It extends AlphaFold's capabilities by incorporating additional run options, such as customizable multimeric structural templates (TrueMultimer), [MMseqs2](https://github.com/soedinglab/MMseqs2) multiple sequence alignment (MSA) via [ColabFold](https://github.com/sokrypton/ColabFold) databases, protein fragment predictions, and the ability to incorporate mass spec data as an input using [AlphaLink2](https://github.com/Rappsilber-Laboratory/AlphaLink2/tree/main).

Although it is recommended to use AlphaPulldown via **Snakemake pipeline**, it is also possible to run two-step pipeline composed of **python scripts**. For details on using the scripts, please refer to the [**documentation**](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#0-installation)

For contributors and maintainers, there is now a dedicated [**Testing**](https://github.com/KosinskiLab/AlphaPulldown/wiki/Testing) page describing the test layout, CI jobs, coverage reporting, and recommended local commands.

To enable faster usage and avoid redundant feature recalculations, we have developed a [public database](https://alphapulldown.s3.embl.de/index.html) containing precomputed features for all major model organisms. You can browse the full list and download individual features at https://alphapulldown.s3.embl.de/index.html or https://s3.embl.de/alphapulldown/index.html. 

For more details, [click here](https://github.com/KosinskiLab/AlphaPulldown/blob/main/README.md#features-database).

***

# Overview

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://github.com/KosinskiLab/AlphaPulldown/blob/d0216854d8202e5749457788ca5f81ca5daf24e2/manuals/AP_pipeline_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="https://github.com/KosinskiLab/AlphaPulldown/blob/d0216854d8202e5749457788ca5f81ca5daf24e2/manuals/AP_pipeline.png">
  <img alt="Shows an illustrated sun in light mode and a moon with stars in dark mode." src="https://github.com/KosinskiLab/AlphaPulldown/blob/d0216854d8202e5749457788ca5f81ca5daf24e2/manuals/AP_pipeline.png">
</picture>

<p align='center'> <strong>Figure 1</strong> Overview of AlphaPulldown worflow </p>

The AlphaPulldown workflow involves the following 3 steps:

1. **Create and store MSA and template features**: 

   In this step, AlphaFold searches preinstalled databases using HMMER for each queried protein sequence and calculates multiple sequence alignments (MSAs) for all found homologs. It also searches for homolog structures to use as templates for feature generation. This step only requires CPU.

   Customizable options include:
   * To speed up the search process, [MMSeq2](https://doi.org/10.1038/s41592-022-01488-1) can be used instead of the default HHMER — either via the ColabFold remote server, or, for AlphaFold 3, run locally on your own GPU against your own databases.
   * Use custom MSA.
   * Use a custom structural template, including a multimeric one (TrueMultimer mode).

2. **Structure prediction**: 

   In this step, the AlphaFold neural network runs and produces the final protein structure, requiring GPU. A key strength of AlphaPulldown is its ability to flexibly define how proteins are combined for the structure prediction of protein complexes. Here are the three main approaches you can use:
   
   <picture>
     <source media="(prefers-color-scheme: dark)" srcset="https://github.com/KosinskiLab/AlphaPulldown/blob/d0216854d8202e5749457788ca5f81ca5daf24e2/manuals/AP_modes_dark.png">
     <source media="(prefers-color-scheme: light)" srcset="https://github.com/KosinskiLab/AlphaPulldown/blob/d0216854d8202e5749457788ca5f81ca5daf24e2/manuals/AP_modes.png">
     <img alt="Shows an illustrated sun in light mode and a moon with stars in dark mode." src="https://github.com/KosinskiLab/AlphaPulldown/blob/d0216854d8202e5749457788ca5f81ca5daf24e2/manuals/AP_modes.png">
   </picture>
   
   <p align='center'> <strong>Figure 2</strong> Three typical scenarios covered by AlphaPulldown</p>
   
   * **Single file** (custom mode or homo-oligomer mode): Create a file where each row lists the protein sequences you want to predict together or each row tells the program to model homo-oligomers with your specified number of copies.
   
   * **Multiple Files** (pulldown mode): Provide several files, each containing protein sequences. AlphaPulldown will automatically generate all possible combinations by pairing rows of protein names from each file.
   
   * **All versus all**: AlphaPulldown will generate all possible non-redundant combinations of proteins in the list.
   
   Additionally, AlphaPulldown also allows:
   * Predict several independent folds in one process, so the model is loaded and compiled once per batch rather than once per fold — worthwhile when many predictions are individually short.
   * Select only region(s) of proteins that you want to predict instead of the full-length sequences.
   * Adjust MSA depth to control the influence of the initial MSA on the final model.
   * Integrate high-throughput crosslinking data with AlphaFold modeling via [AlphaLink2](https://github.com/Rappsilber-Laboratory/AlphaLink2/tree/main).

3. **Downstream analysis of results**: 

   The results for all predicted models can be systematized using one of the following options:
   * A table containing various scores and physical parameters of protein complex interactions.
   * A Jupyter notebook with interactive 3D protein models and PAE plots.
   * Diagnostic plots (MSA coverage, pLDDT, PAE, contact map) and protein–protein interaction network plots produced from the score table.

***

# Companion tools

These projects from the Kosinski Lab work on top of AlphaPulldown predictions and may be useful as part of your downstream pipeline:

* [**AlphaJudge**](https://github.com/KosinskiLab/AlphaJudge) — validation pipeline that combines AlphaFold confidence metrics (ipTM, pTM, pLDDT, PAE) with computed biophysical interface metrics (contacts, buried area) and exports a CSV for ranking AF2 / AF3 complexes.
* [**APLit**](https://github.com/KosinskiLab/aplit) — a Streamlit web UI for browsing AlphaPulldown runs, visualising AF2 / AF3 outputs, and (optionally) overlaying AlphaJudge interface scores.

<br>
