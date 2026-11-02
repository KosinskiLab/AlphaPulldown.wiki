AlphaPulldown can be used as a set of scripts for every particular step.

1. [`create_individual_features.py`](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#1-compute-multiple-sequence-alignment-msa-and-template-features-cpu-stage): generates multiple sequence alignments (MSA), identifies structural templates, and stores the results in monomeric feature `.pkl` files.
2. [`run_multimer_jobs.py`](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#2-predict-structures-gpu-stage): runs structure prediction.
3. [`create_notebook.py`](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#create-jupyter-notebook) and [`alpha-analysis.sif`](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#create-results-table): prepare an interactive Jupyter Notebook and a results table, respectively.

# 0. Installation

## 0.1. Get the source checkout

```bash
git clone --recurse-submodules https://github.com/KosinskiLab/AlphaPulldown.git
cd AlphaPulldown
````

## 0.2. Create environment and install AlphaPulldown

> [!NOTE]
> Install AlphaPulldown from the repository root to enable backend-specific extras.

We recommend separate environments for AlphaFold2 and AlphaFold3.

### AlphaFold2 backend

```bash
mamba create -y -n AlphaPulldown -c conda-forge -c bioconda \
  python=3.10 \
  kalign2 \
  hmmer \
  hhsuite
mamba activate AlphaPulldown

python -m pip install ".[alphafold2]"
```

> [!IMPORTANT]
> **Patch HHblits before generating AlphaFold2 features.**
> The `hhsuite` conda package (3.3.0, the newest release) contains a bug that aborts
> long queries with `MergeMasterSlave: did not find N match states in sequence 1`.
> HHblits keys its realignment bookkeeping by database entry *name*, but those names
> are unique only within one database — and AlphaFold searches BFD and UniRef30
> together, so identically named entries collide. It is deterministic: affected
> proteins fail the same way on every retry, typically after 1–2 hours.
> [soedinglab/hh-suite#389](https://github.com/soedinglab/hh-suite/pull/389) fixes it
> but is unmerged, and master still carries the bug, so build it yourself:
>
> ```bash
> git clone --recursive https://github.com/soedinglab/hh-suite.git
> cd hh-suite
> curl -sSL https://github.com/soedinglab/hh-suite/pull/389.diff \
>   | git apply --exclude=data/test.sh
> sed -i 's/set(HHSUITE_VERSION_PATCH 0)/set(HHSUITE_VERSION_PATCH 1)/' CMakeLists.txt
> cmake -B build -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_BUILD_TYPE=Release \
>   -DCMAKE_INSTALL_PREFIX="$CONDA_PREFIX"
> cmake --build build -j"$(nproc)" && cmake --install build
> hhblits -h | head -1      # should print: HHblits 3.3.1
> ```
>
> The version bump to `3.3.1` is deliberate — it makes features generated with the
> patched binary distinguishable in the recorded metadata. If you would rather not
> overwrite the conda binary, install it elsewhere and pass
> `--hhblits_binary_path /path/to/hhblits` to `create_individual_features.py`.
> The AlphaFold3 pipeline uses jackhmmer/nhmmer instead of HHblits and is unaffected.

Optional sanity check:

```bash
python - <<'PY'
import jax
print(jax.__version__)
print(jax.local_devices(backend="gpu"))
PY
```

### AlphaFold3 backend

```bash
mamba create -y -n AlphaPulldown_alphafold3 -c conda-forge -c bioconda \
  python=3.11 \
  kalign2 \
  hmmer \
  hhsuite \
  libcifpp \
  sqlite
mamba activate AlphaPulldown_alphafold3

python -m pip install ".[alphafold3]"
python -m pip install --no-deps -e ./alphafold3
build_data
```

Optional sanity check:

```bash
python - <<'PY'
import alphafold3.cpp
import jax
print(jax.__version__)
print(jax.local_devices(backend="gpu"))
print(alphafold3.cpp.__file__)
PY
```

> [!IMPORTANT]
> For AlphaFold3, the root AlphaPulldown install alone is not enough.
> The vendored `alphafold3` package must also be installed and built as shown above.

> [!NOTE]
> **For older AlphaFold databases**:
> If you have not updated your databases according to AlphaFold 2.3.x requirements, use the legacy branch:
> [[AlphaFold-2.2.0](https://github.com/KosinskiLab/AlphaPulldown/tree/AlphaFold-2.2.0)](https://github.com/KosinskiLab/AlphaPulldown/tree/AlphaFold-2.2.0)

## 0.3. Installation for the downstream analysis tools

Install the CCP4 package for the analysis step:

```bash
singularity pull docker://kosinskilab/fold_analysis:latest
singularity build --sandbox <writable_image_dir> fold_analysis_latest.sif

tar xvzf ccp4-9.0.003-linux64.tar.gz
cd ccp4-9
cp bin/pisa bin/sc <writable_image_dir>/software/
cp -rn lib/* <writable_image_dir>/software/lib64/

singularity build <new_image.sif> <writable_image_dir>
```

## 0.4. Installation for cross-link input data by [[AlphaLink2](https://github.com/Rappsilber-Laboratory/AlphaLink2/tree/main)](https://github.com/Rappsilber-Laboratory/AlphaLink2/tree/main) (optional)

1. Install PyTorch (example for CUDA 11.8):

```bash
pip3 install torch==2.5.1+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
```

> [!WARNING]
> AlphaLink2 uses PyTorch while AlphaFold uses JAX. Use separate environments to avoid conflicts.

2. Compile UniCore:

```bash
git clone https://github.com/dptech-corp/Uni-Core.git
cd Uni-Core
pip3 install .
python -c "import unicore"
```

Warnings about fused kernels are expected and safe to ignore.

3. Download checkpoints from Zenodo and extract the file:

`AlphaLink-Multimer_SDA_v3.pt`

## 0.5. Installation for developers

Only for developers modifying AlphaPulldown.

Please [[add your SSH key to your GitHub account](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/adding-a-new-ssh-key-to-your-github-account)](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/adding-a-new-ssh-key-to-your-github-account).

<details>
<summary><b>Instructions</b></summary>

1. Clone the repository:

```bash
git clone --recurse-submodules git@github.com:KosinskiLab/AlphaPulldown.git
cd AlphaPulldown
```

2. Create an environment for the backend you want to work on.

AF2:

```bash
mamba create -y -n AlphaPulldown -c conda-forge -c bioconda \
  python=3.10 \
  kalign2 \
  hmmer \
  hhsuite
mamba activate AlphaPulldown

python -m pip install ".[alphafold2,test]"
```

AF3:

```bash
mamba create -y -n AlphaPulldown_alphafold3 -c conda-forge -c bioconda \
  python=3.11 \
  kalign2 \
  hmmer \
  hhsuite \
  libcifpp \
  sqlite
mamba activate AlphaPulldown_alphafold3

python -m pip install ".[alphafold3,test]"
python -m pip install --no-deps -e ./alphafold3
build_data
```

3. Optional editable install of the root package:

```bash
python -m pip install -e . --no-deps
```

4. Run tests during development:

```bash
pytest
pytest -n auto --dist loadfile test/unit
pytest test/integration
```

5. Before pushing:

```bash
pytest -n auto --dist loadfile test/unit
pytest test/integration
```

GPU and Slurm tests must be run separately on a suitable cluster.

</details>

# 1. Compute multiple sequence alignment (MSA) and template features (CPU stage)

> [!Note]
> If you work with proteins from model organisms you can directly download the features files from the [[AlphaPulldown Features Database](https://github.com/KosinskiLab/AlphaPulldown/wiki/Features-Database)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Features-Database) and skip this step.

## 1.1. Basic run

This is a general example of `create_individual_features.py` usage. For information on running specific tasks or parallel execution on a cluster, please refer to the corresponding sections of this chapter.

### Input

At this step, you need to provide a [[protein FASTA format](https://www.ncbi.nlm.nih.gov/WebSub/html/help/protein.html)](https://www.ncbi.nlm.nih.gov/WebSub/html/help/protein.html) file with all protein sequences that will be used for complex prediction.

Example of a FASTA file (`sequences.fasta`):

```plaintext
>proteinA
SEQUENCEOFPROTEINA
>proteinB
SEQUENCEOFPROTEINB
```

### Script Execution

Activate the AlphaPulldown environment and run the script `create_individual_features.py` as follows:

```bash
mamba activate AlphaPulldown
create_individual_features.py \
  --fasta_paths=<sequences.fasta> \
  --data_dir=<path to alphafold databases> \
  --output_dir=<dir to save the output objects> \
  --max_template_date=<any date you want, format like: 2050-01-01>
```

* Instead of `<sequences.fasta>` provide a path to your input FASTA file. You can also provide multiple comma-separated files.<br>
* Instead of `<path to alphafold databases>` provide a path to the genetic database (see [[0. Alphafold-databases](https://github.com/KosinskiLab/AlphaPulldown/wiki/Features-Database#installation)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Features-Database#installation) of the installation part).<br>
* Instead of `<dir to save the output objects>` provide a path to the output directory, where your features files will be saved.<br>
* A date in the flag `--max_template_date` is needed to restrict the search of protein structures that are deposited before the indicated date. Unless the date is later than the date of your local genomic database's last update, the script will search for templates among all available structures.

From AlphaPulldown 2.11.1, feature searches accept `--msa_tools_n_cpu` for AlphaFold 2 and `--jackhmmer_n_cpu`, `--nhmmer_n_cpu` and `--hmmsearch_n_cpu` for AlphaFold 3. Each defaults to 8 CPUs per search; `--hmmsearch_n_cpu=0` selects serial search. AlphaFold 3 can run four protein searches or three RNA searches concurrently, so allocate enough total job CPUs. In Snakemake, set these under `create_feature_arguments` and set the total allocation with `feature_threads`. Both prediction images include the patched HMMER build.

Features calculation script `create_individual_features.py` has several optional FLAGS:

<details>
<summary>
Full list of arguments (FLAGS):
</summary>

* `--[no]save_msa_files`: By default is **False** to save storage stage but can be changed into **True**. If it is set to `True`, the program will create an individual folder for each protein. The output directory will look like:

  ```plaintext
  output_dir
       |- proteinA.pkl
       |- proteinA
             |- uniref90_hits.sto
             |- pdb_hits.sto
             |- etc.
       |- proteinB.pkl
       |- proteinB
             |- uniref90_hits.sto
             |- pdb_hits.sto
             |- etc.
  ```

  If `save_msa_files=False` then the `output_dir` will look like:

  ```plaintext
  output_dir
       |- proteinA.pkl
       |- proteinB.pkl
  ```

* `--[no]use_precomputed_msas`: Default value is `False`. However, if you already have MSA files for your proteins, set this parameter to `True` and arrange your MSA files in the format below:

  ```plaintext
  example_directory
       |- proteinA 
             |- uniref90_hits.sto
             |- pdb_hits.sto
             |- ***.a3m
             |- etc
       |- proteinB
             |- ***.sto
             |- etc
  ```

  Then, in the command line, set `output_dir=/path/to/example_directory`.

* `--[no]skip_existing`: Default is `False` but if you have already run step 1 for some proteins and now add new proteins to the list, you can change `skip_existing` to `True` to avoid rerunning the same procedure for previously calculated proteins.

* `--seq_index`: Default is `None` and the program will run predictions one by one in the given files. However, you can set `seq_index` to a different number if you want to run an array of jobs in parallel; then the program will only run the corresponding job specified by `seq_index`. For example, the program only calculates features for the 1st protein in your FASTA file if `seq_index` is set to 1. See also the Slurm sbatch script below for an example of parallel execution. :exclamation: `seq_index` starts from 1.

* `--[no]use_mmseqs2`: Use MMseqs2 remotely or not. Default is `False`.

* `--[no]skip_msa`: Generate query-only (single-sequence) features without running any MSA database search. Default is `False`. Useful for rapid screening or environments without access to large databases. Feature pickles produced with `--skip_msa` must be used with `--pair_msa=False` in `run_structure_prediction.py` — combining them with paired MSA raises an error. See also [§1.5 Skip-MSA mode](#15-skip-msa-mode-single-sequence-features-without-database-search).

FLAGS related to TrueMultimer mode:

* `--path_to_mmt`: Path to a directory with multimeric template mmCIF files.

* `--description_file`: Path to the text file with descriptions for generating features. **Please note**, the first column must be an exact copy of the protein description from your FASTA files. Please consider shortening them in FASTA files using your favorite text editor for convenience. These names will be used to generate pickle files with monomeric features.

The `description.csv` for the NS1-P85B complex should look like:

```plaintext
>sp|P03496|NS1_I34A1,3L4Q.cif,A
>sp|P23726|P85B_BOVIN,3L4Q.cif,C
```

In this example, we refer to the NS1 protein as chain A and to the P85B protein as chain C in multimeric template `3L4Q.cif`.

**Please note** that your template will be renamed to a PDB code taken from `*_entry_id*`. If you use a `.pdb` file instead of `.cif`, AlphaPulldown will first try to parse the PDB code from the file. Then it will check if the filename is 4 letters long. If it is not, it will generate a random 4-letter code and use it as the PDB code.

* `--threshold_clashes`: Threshold for VDW overlap to identify clashes. The VDW overlap between two atoms is defined as the sum of their VDW radii minus the distance between their centers. If the overlap exceeds this threshold, the two atoms are considered clashing. A positive threshold is how far the VDW surfaces are allowed to interpenetrate before considering the atoms clashing. (default: 1000, i.e. no threshold; for thresholding, use 0.6-0.9).

* `--hb_allowance`: Additional allowance for hydrogen bonding (default: 0.4) used for identifying clashing residues to be removed from a multimeric template. An allowance > 0 reflects the observation that atoms sharing a hydrogen bond can come closer to each other than would be expected from their VDW radii. The allowance is only subtracted for pairs comprised of a donor (or donor-borne hydrogen) and an acceptor. This is equivalent to using smaller radii to characterize hydrogen-bonding interactions.

* `--plddt_threshold`: Threshold for pLDDT score (default: 0) to be removed from a multimeric template (all residues with `pLDDT > plddt_threshold` are removed and modeled from scratch). Can be used only when multimeric templates are models generated by AlphaFold.

* `--new_uniclust_dir`: Use this if you want to overwrite the default path to the UniClust database.

* `--[no]use_hhsearch`: Use HHsearch instead of HMMsearch when looking for a structural template. Default is `False`.

* `--[no]multiple_mmts`: Use multiple multimeric templates per chain. Default is `False`.

</details>

### Output

The result of `create_individual_features.py` is pickle-format features for each protein from the input FASTA file (e.g. `sequence_name_A.pkl` and `sequence_name_B.pkl`) stored in the `output_dir`.

> [!NOTE]
> The name of the pickles will be the same as the descriptions of the sequences in FASTA files (e.g. `>protein_A` in the FASTA file will yield `proteinA.pkl`). Note that special symbols such as `| : ; #` after `>` will be replaced with `_`.

### Next step

Proceed to the next step [[2.1 Basic Run](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run).

## 1.2. Example bash scripts for SLURM (EMBL cluster)

If you run AlphaPulldown on a computer cluster, you may want to execute feature creation in parallel. Here, we provide an example suitable for a cluster that uses SLURM Workload Manager.

<details>
<summary>For more details about SLURM on the EMBL cluster, please refer to the [EMBL Cluster wiki](https://wiki.embl.de/cluster/Main_Page) using the EMBL network.</summary>

### Input

For the following example, we will use [`[example_2_sequences.fasta](https://github.com/KosinskiLab/AlphaPulldown/blob/main/manuals/example_data/example_2_sequences.fasta)`](https://github.com/KosinskiLab/AlphaPulldown/blob/main/manuals/example_data/example_2_sequences.fasta) as input.

### Script Execution

Create the `create_individual_features_SLURM.sh` script and place the following code in it using vi, nano, or any other text editor. Replace input parameters with the appropriate arguments for the `create_individual_features.py` script as described in [[Basic run](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#11-basic-run)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#11-basic-run) or any other type of run you intend to execute:

```bash
#!/bin/bash

# A typical run takes a couple of hours but may be much longer
#SBATCH --job-name=array
#SBATCH --time=10:00:00

# log files:
#SBATCH -e logs/create_individual_features_%A_%a_err.txt
#SBATCH -o logs/create_individual_features_%A_%a_out.txt

# qos sets priority
#SBATCH --qos=normal

# Limit the run to a single node
#SBATCH -N 1

# Adjust this depending on the node
#SBATCH --ntasks=8
#SBATCH --mem=64000

module load Mamba
mamba activate AlphaPulldown

# CUSTOMIZE THE FOLLOWING SCRIPT PARAMETERS FOR YOUR SPECIFIC TASK:
create_individual_features.py \
  --fasta_paths=example_1_sequences.fasta \
  --data_dir=/scratch/AlphaFold_DBs/2.3.2 \
  --output_dir=/scratch/mydir/test_AlphaPulldown/ \
  --max_template_date=2050-01-01 \
  --skip_existing=True \
  --seq_index=$SLURM_ARRAY_TASK_ID
```

Execute the following commands, replacing `<sequences.fasta>` with the path to your input FASTA file:

```bash
mkdir logs
# Count the number of jobs corresponding to the number of sequences:
count=`grep ">" <sequences.fasta> | wc -l`
# Run the job array, 100 jobs at a time:
sbatch --array=1-$count%100 create_individual_features_SLURM.sh
```

<details>
<summary>If you have several FASTA files, use the following commands:</summary>

Example for two files (for more files, create `count3`, `count4`, etc. variables and add them to the sum of counts):

```bash
mkdir logs
# Count the number of jobs corresponding to the number of sequences:
count1=`grep ">" <sequences1.fasta> | wc -l`
count2=`grep ">" <sequences2.fasta> | wc -l`
count=$(( $count1 + $count2 ))
# Run the job array, 100 jobs at a time:
sbatch --array=1-$count%100 create_individual_features_SLURM.sh
```

</details>

### Next step

Proceed to the next step [[2.2 Example run with SLURM (EMBL cluster)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#22-example-run-with-slurm-embl-cluster)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#22-example-run-with-slurm-embl-cluster).

</details>

## 1.3. Run using MMseqs2 and ColabFold databases (faster)

MMseqs2 is another method for homolog search and MSA generation. It offers an alternative to the default HMMER and HHblits used by AlphaFold. The results of these different approaches might lead to slightly different protein structure predictions due to variations in the captured evolutionary information within the MSAs. AlphaPulldown supports the MMseqs2 search implementation made by [[ColabFold](https://github.com/sokrypton/ColabFold)](https://github.com/sokrypton/ColabFold), which also provides a web server for MSA generation, so no local installation of databases is needed.

> **Cite:** If you use MMseqs2, please remember to cite:
> Mirdita M, Schütze K, Moriwaki Y, Heo L, Ovchinnikov S, Steinegger M. ColabFold: Making protein folding accessible to all. Nature Methods (2022) doi: 10.1038/s41592-022-01488-1

<details>

### Run MMseqs2 remotely

> **CAUTION:** To avoid overloading the remote server, do not submit a large number of jobs simultaneously. If you want to calculate MSAs for many sequences, please use [[MMseqs2 locally](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#run-mmseqs2-locally)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#run-mmseqs2-locally).

To run `create_individual_features.py` using MMseqs2 remotely, add the `--use_mmseqs2=True` flag:

```bash
mamba activate AlphaPulldown
create_individual_features.py \
  --fasta_paths=<sequences.fasta> \
  --data_dir=<path to alphafold databases> \
  --output_dir=<dir to save the output objects> \
  --use_mmseqs2=True \
  --max_template_date=<any date you want, format like: 2050-01-01>
```

### Output

After the script run is finished, your `output_dir` will look like this:

```plaintext
output_dir
   |-proteinA.a3m
   |-proteinA_env/
   |-proteinA.pkl
   |-proteinB.a3m
   |-proteinB_env/
   |-proteinB.pkl
   ...
```

Proceed to the next step [[2.1 Basic Run](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run).

### Run MMseqs2 locally with ColabFold databases

For the ColabFold route below, AlphaPulldown does **not** provide an interface or code to run MMseqs2 locally, nor will it install MMseqs2 or any other required programs. (AlphaPulldown also has a built-in local MMseqs2 path, for AlphaFold 3 since 2.8.0 and AlphaFold 2 since 2.9.0 — see [Batched local MMseqs2 (AlphaFold 2 and 3)](#batched-local-mmseqs2-alphafold-2-and-3) below.) The user must install MMseqs2, ColabFold databases, ColabFold search, and other required dependencies and run MSA alignments first. An example guide can be found on the [[ColabFold GitHub](https://github.com/sokrypton/ColabFold)](https://github.com/sokrypton/ColabFold).

Suppose you have successfully run MMseqs2 locally using the `colab_search` program; it will generate an A3M file for each protein of interest. Then your `output_dir` should look like this:

```plaintext
output_dir
   |-0.a3m
   |-1.a3m
   |-2.a3m
   |-3.a3m
   ...
```

These `.a3m` files from `colabfold_search` are inconveniently named. We therefore provide a `rename_colab_search_a3m.py` script to help you rename them. Download the script from [https://github.com/KosinskiLab/AlphaPulldown/blob/main/alphapulldown/scripts/rename_colab_search_a3m.py](https://github.com/KosinskiLab/AlphaPulldown/blob/main/alphapulldown/scripts/rename_colab_search_a3m.py) and run:

```bash
cd output_dir
python rename_colab_search_a3m.py path_to_fasta_file_you_used_as_input_for_colabfold_search
```

Then your `output_dir` will become:

```plaintext
output_dir
   |-proteinA.a3m
   |-proteinB.a3m
   |-proteinC.a3m
   |-proteinD.a3m
   ...
```

Here, `proteinA`, `proteinB`, etc. correspond to the names in your input FASTA file (e.g. `>proteinA` will give you `proteinA.a3m`, `>proteinB` will give you `proteinB.a3m`, etc.).

> **NOTE:** You can also provide your own custom MSA file in `.a3m` format instead of using the files created by MMseqs2 or standard HMMER. Place appropriately named files in the output directory and use the code as follows.

After this, go back to your project directory with the original FASTA file and point to this directory in the command:

```bash
mamba activate AlphaPulldown
create_individual_features.py \
  --fasta_paths=<sequences.fasta> \
  --data_dir=<path to alphafold databases> \
  --output_dir=<output_dir> \
  --skip_existing=False \
  --use_mmseqs2=True \
  --seq_index=<any number you want or skip the flag to run all one after another>
```

AlphaPulldown will automatically search each protein's corresponding `.a3m` files. In the end, your `output_dir` will look like:

```plaintext
output_dir
   |-proteinA.a3m
   |-proteinA.pkl
   |-proteinB.a3m
   |-proteinB.pkl
   |-proteinC.a3m
   |-proteinC.pkl
   ...
```

### Next step

Proceed to the next step [[2.1 Basic Run](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run).

</details>

### Batched local MMseqs2 (AlphaFold 2 and 3)

AlphaPulldown can run MMseqs2 itself, against your own databases (AlphaFold 3 since 2.8.0,
AlphaFold 2 since 2.9.0) — no ColabFold server and no separate `colab_search` step.
Proteins are split into bounded shards searched with MMseqs2, then a CPU stage runs the
backend's own template search and writes one standard AF3 JSON per chain, or one
AlphaFold 2 feature pickle.

Off by default. The remote `--use_mmseqs2` path is unchanged.

#### Databases

**Protein — four, padded.** The GPU prefilter needs `makepaddedseqdb` output:

```bash
mmseqs makepaddedseqdb /source/uniref90 /db/mmseqs/uniref90
```

**RNA — three, not padded.** A nucleotide search cannot use the GPU prefilter, so plain
`createdb` is enough: `rfam`, `rnacentral`, `nt_rna`. All three ship with the standard
AlphaFold 3 download. `scripts/setup_databases.sh --mmseqs --mmseqs-rna` builds both sets.

All three RNA databases are required together — AlphaFold 3 merges them into one unpaired
MSA, so a subset silently produces a shallower alignment. The MMseqs2 databases are
**additive**: the native AlphaFold 3 database tree is still required, because finalization
keeps AF3's own template search.

#### Running it

```bash
python -m alphapulldown.scripts.create_batch_msas \
  --fasta_paths complex.fasta --summary_path shard.json --msa_output_dir msas/ \
  --mmseqs_temp_dir /local-fast-scratch/mmseqs \
  --mmseqs_uniref90_database_path  /db/mmseqs/uniref90_gpu  --mmseqs_uniref90_database_id  uniref90-2026-08 \
  --mmseqs_mgnify_database_path    /db/mmseqs/mgnify_gpu    --mmseqs_mgnify_database_id    mgnify-2026-08 \
  --mmseqs_small_bfd_database_path /db/mmseqs/small_bfd_gpu --mmseqs_small_bfd_database_id small-bfd-2026-08 \
  --mmseqs_uniprot_database_path   /db/mmseqs/uniprot_gpu   --mmseqs_uniprot_database_id   uniprot-2026-08
```

Then `finalize_batch_features.py` as usual. For AlphaFold 2, pass `--data_pipeline alphafold2`
to it: it writes the `<name>.pkl` the AlphaFold 2 backend reads, with templates from the
AlphaFold 2 database tree (hmmsearch, or hhsearch against PDB70 with `--use_hhsearch`). The
MSA recipe is AlphaFold 2's `reduced_dbs` set, without the BFD/UniRef30 HHblits arm; see
[docs/mmseqs2_rna.md](https://github.com/KosinskiLab/AlphaPulldown/blob/main/docs/mmseqs2_rna.md#alphafold-2).
Add `--mmseqs_rfam_database_path`,
`--mmseqs_rnacentral_database_path` and `--mmseqs_nt_rna_database_path` for RNA chains.
Which flags are required depends on what the FASTA contains, so a protein-only shard
needs no RNA databases and vice versa.

Under Snakemake this is all driven by `mmseqs2_features` in `config/config.yaml`; see the
[README](https://github.com/KosinskiLab/AlphaPulldownSnakemake#batched-local-mmseqs2-features-alphafold-2-and-3).

#### RNA chains

An AlphaFold 3 RNA chain gets one unpaired MSA and nothing else — no paired MSA, no
templates, since AlphaFold 3 pairs and templates protein chains only.

- **Alphabet.** AlphaFold 3 tokenises RNA over `A/C/G/U`; anything else becomes the
  unknown nucleotide. Give queries as RNA (`U`, not `T`) — a `T` is rejected rather than
  guessed at.
- **RNA runs on CPU** regardless of the GPU setting, because the prefilter needs a padded
  protein database.
- DNA is not supported by this path, and AlphaFold 2 has no RNA MSA features.

#### How the MSAs compare to jackhmmer

MMseqs2 has been used to build AlphaFold MSAs for years (ColabFold does exactly this), but
it is not the *same* search. Measured on eight *B. subtilis* proteins, MMseqs2 reached
about 90% of jackhmmer's unpaired depth overall and 54–68% on the shallowest families.

For AlphaFold 3, whether that costs prediction accuracy is untested. For AlphaFold 2,
against native `reduced_dbs` features on 12 heterodimers released after AF2-multimer's
training cutoff, top-ranked DockQ averaged 0.56 against 0.59. `compare_msa_backends.py` reports
recall, precision, Jaccard and Neff against a native run, so you can check your own
targets rather than trusting a single benchmark.

#### Tuning and caveats

- Ampere or newer GPUs give full performance; Turing works at reduced speed. Databases
  larger than VRAM stream from host RAM, which is slower. Put databases and `temp_dir` on
  fast local storage.
- Both prediction images bundle the same pinned MMseqs2 build at `/opt/mmseqs/bin/mmseqs`,
  the only supported `binary_path`.
- Cache identity covers the binary, database identifiers, hit limits, E-value and the
  template cutoff, so changing provenance schedules fresh outputs.
- MMseqs2 can crash (SIGSEGV) on particular RNA queries against `nt_rna` while succeeding
  for the same query on smaller databases. That is an upstream fault; the error names the
  chain and says retrying will not help.

### Next step

Proceed to [2.1 Basic Run](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run).

## 1.4. Run with custom templates (TrueMultimer)

Instead of using the default search through the PDB database for structural templates, you can provide a custom database. AlphaPulldown supports a feature called "True Multimer," which allows AlphaFold to use multi-chain structural templates during the prediction process. This can be beneficial for protein complexes where the arrangement of the chains may vary.

<details>
<summary>Details</summary>

### Input

1. **Prepare a FASTA file:** Create a FASTA file containing all protein sequences that will be used for predictions as outlined in [[1.1 Basic run](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#11-basic-run)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#11-basic-run).
2. **Create a template directory:** Designate a folder (e.g. `templates`) to store your custom template files in PDB or CIF format.
3. **Create a description file:** This `description.csv` file links protein sequences to templates:

```plaintext
>proteinA,TMPL.cif,A
>proteinB,TMPL.cif,B
```

* **Column 1** (`>proteinA`): must exactly match protein descriptions from your FASTA file, including the `>` symbol.
* **Column 2** (`TMPL.cif`): the filename of your template structure in PDB or CIF format.
* **Column 3** (`A`): the chain ID within the template that the query sequence corresponds to.

The result `.pkl` files will be stored as: `proteinA.TMPL.cif.A.pkl` and `proteinB.TMPL.cif.B.pkl`.

**For multiple templates:** If you want to provide multiple templates for a single protein, add additional rows with the same protein name but different templates and chain IDs and use the flag `--multiple_template=True`:

```plaintext
>proteinA,TMPL.cif,A
>proteinA,TMP2.cif,B
>proteinB,TMPL.cif,B
```

> **CAUTION:** Even though you can use multiple templates for a single chain, this feature is not fully supported in AlphaPulldown yet and might produce unexpected results.

> **NOTE:** Your template will be renamed to a PDB code taken from `*_entry_id*`. If you use a `.pdb` file instead of `.cif`, AlphaPulldown will first try to parse the PDB code from the file. Then it will check whether the filename is 4 letters long. If it is not, it will generate a random 4-letter code and use it as the PDB code.

### Script Execution

> **Tip:** If you have already generated feature files (`.pkl`) for protein sequences without custom templates or with different templates, instead of generating them again with the new template, you can go directly to the [[prediction step](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#25-run-with-custom-templates-truemultimer)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#25-run-with-custom-templates-truemultimer) and use `templates` and `description.csv` in combination with previously generated features. During the run, AlphaPulldown will replace templates in the features `.pkl` file with the new one.

Run the following script:

```bash
create_individual_features.py \
  --fasta_paths=<sequences.fasta> \
  --path_to_mmt=<path to template directory> \
  --description_file=<description.csv> \
  --data_dir=<path to alphafold databases> \
  --output_dir=<dir to save the output objects> \
  --max_template_date=<any date you want, format like: 2050-01-01> \
  --save_msa_files=True \
  --use_precomputed_msas=True \
  --skip_existing=True
```

Compared to [[1.1 Basic run](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#11-basic-run)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#11-basic-run), this example differs in:

* `--path_to_mmt=<path to template directory>`: path to your `templates` directory with custom template files in PDB or CIF format.
* `--description_file=<description.csv>`: path to the description file.

> **Warning!** Feature files generated with custom templates have the same names as standard feature files. To avoid overwriting existing feature files or skipping their generation if `--skip_existing=True`, please create a separate directory to save custom features.

### Output

Pickle-format features for each protein in the `description.csv` file stored in the `output_dir`.

### Next step

Go to the next step [[2.5. Run with custom templates (TrueMultimer)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#25-run-with-custom-templates-truemultimer)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#25-run-with-custom-templates-truemultimer).

</details>

## 1.5. Skip-MSA mode (single-sequence features without database search)

If you want to generate features without running bulk MSA database searches — for example, for rapid screening or in environments without access to large genetic databases — use the `--skip_msa` flag. AlphaPulldown will create query-only (single-sequence) feature pickles instead of full MSA-backed features.

### Script Execution

```bash
mamba activate AlphaPulldown
create_individual_features.py \
  --fasta_paths=<sequences.fasta> \
  --output_dir=<dir to save the output objects> \
  --skip_msa=True
```

> [!NOTE]
> `--data_dir` is not required in skip-MSA mode since no database searches are performed.

> [!IMPORTANT]
> Feature pickles generated with `--skip_msa=True` must be used with `--pair_msa=False` when running structure prediction. Combining skip-MSA features with paired-MSA inference will raise an error. See [§2.1](#21-basic-run) for the `--pair_msa` flag.

### Output

The same pickle-format features as a standard run, but containing only the query sequence as the MSA (no homologues). These can be passed to `run_multimer_jobs.py` or `run_structure_prediction.py` as usual, with `--pair_msa=False`.

<br>

## 1.6. Local MMseqs2 on a GPU (AlphaFold 2 and 3)

Section 1.3 uses the ColabFold *remote* MMseqs2 server and produces AlphaFold2 features.
This is the *local* alternative: MMseqs2 runs on your own hardware against your own
databases and produces AlphaFold 3 features, or AlphaFold 2 feature pickles. It is off by
default and needs GPU-padded databases you build yourself.

> **Cite:** the ColabFold paper above, and for the GPU implementation:
> Kallenborn F. et al. GPU-accelerated homology search with MMseqs2.

<details>

### Prepare the databases

Every database must be padded for GPU search, from an existing MMseqs2 database:

```bash
mmseqs makepaddedseqdb /source/uniref90  /db/mmseqs/uniref90
mmseqs makepaddedseqdb /source/mgnify    /db/mmseqs/mgnify
mmseqs makepaddedseqdb /source/small_bfd /db/mmseqs/small_bfd
mmseqs makepaddedseqdb /source/uniprot   /db/mmseqs/uniprot
```

Padded databases are also readable by ordinary CPU MMseqs2, so one build serves both
search modes. Sizing note: peak host RAM tracks the **largest** database, not their
total, because they are searched one after another.

### Two stages, or one command

The work splits into a search that needs a GPU but no AlphaFold, and a template step
that needs AlphaFold but no GPU. Run them separately when you want to send them to
different queues:

```bash
# GPU: search MMseqs2 and write one reusable MSA bundle per protein
create_batch_msas.py \
  --fasta_paths=<a.fasta,b.fasta> \
  --msa_output_dir=<dir for MSA bundles> \
  --summary_path=<dir for MSA bundles>/.completed/shard.json \
  --mmseqs_temp_dir=<fast local scratch> \
  --mmseqs_batch_max_sequences=256 \
  --mmseqs_batch_max_residues=100000 \
  --mmseqs_use_gpu=true \
  --mmseqs_split_memory_limit=150G \
  --mmseqs_uniref90_database_path=/db/mmseqs/uniref90 \
  --mmseqs_uniref90_database_id=uniref90-2022_05 \
  --mmseqs_mgnify_database_path=/db/mmseqs/mgnify \
  --mmseqs_mgnify_database_id=mgnify-2022_05 \
  --mmseqs_small_bfd_database_path=/db/mmseqs/small_bfd \
  --mmseqs_small_bfd_database_id=small-bfd \
  --mmseqs_uniprot_database_path=/db/mmseqs/uniprot \
  --mmseqs_uniprot_database_id=uniprot-2021_04

# CPU: native AF3 template search, writing the standard *_af3_input.json
finalize_batch_features.py \
  --fasta_paths=<a.fasta,b.fasta> \
  --msa_input_dir=<dir for MSA bundles> \
  --output_dir=<dir to save features> \
  --data_dir=<path to alphafold databases> \
  --data_pipeline=alphafold3 \
  --max_template_date=2050-01-01 \
  --template_seqres_database_id=<identity of your pdb_seqres> \
  --template_mmcif_database_id=<identity of your mmcif dir>
```

For AlphaFold 2, run the second step with `--data_pipeline=alphafold2`: it writes
`<name>.pkl` with templates from the AlphaFold 2 database tree.
`create_batch_features.py` takes the same flags and runs both stages in one process
(AlphaFold 3 only).

Useful to know:

* **`--mmseqs_use_gpu=false`** runs the same search on CPU. Measured ~2.4x slower and
  ~3.4x more host memory on identical work, but it needs no GPU.
* **`--mmseqs_split_memory_limit`** should match your allocation. Without it MMseqs2
  sizes its database splits from the machine's *physical* memory and ignores any cgroup
  limit, so a large node with a small allocation is killed rather than splitting.
* A search that finds nothing produces an MSA holding only the query. That is legitimate
  for an orphan sequence, so it is a warning rather than an error - but a shard where
  *every* protein comes back query-only fails, because that is what a misconfigured
  database looks like.
* MSA bundles are cached and reused. Cache validity depends on the sequence, the MMseqs2
  build, the search settings, and the database identifiers you supply - so change
  `--mmseqs_*_database_id` whenever you rebuild a database.

### Comparing against the native pipeline

`compare_msa_backends.py` reports depth, coverage and template counts for two sets of
AF3 feature artifacts (add `--artifact_format=af2_pickle` to compare AlphaFold 2 pickles):

```bash
compare_msa_backends.py \
  --reference_dir=<features from the native pipeline> \
  --candidate_dir=<features from MMseqs2> \
  --output_path=comparison.json
```

Measured on eight *B. subtilis* proteins against the same four databases, unique-sequence
recall was 90.2% unpaired and 98.0% paired overall, with identical template counts, but
54-68% unpaired on the shallowest families. Whether that changes a prediction is not
established; treat it as a reason to spot-check your own targets.

</details>

# 2. Predict structures (GPU stage)

## 2.1. Basic run

This is a general example of `run_multimer_jobs.py` usage. For information on running specific tasks or parallel execution on a cluster, please refer to the corresponding sections of this chapter.

### Input

This step requires the pickle files (`.pkl`) generated during the [[first step](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#1-compute-multiple-sequence-alignment-msa-and-template-features-cpu-stage)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#1-compute-multiple-sequence-alignment-msa-and-template-features-cpu-stage). Additionally, you'll need to provide a list of protein combinations in `protein_list.txt` that you intend to predict.

Here is how to structure your combinations file `protein_list.txt`. Protein names should correspond to the names of feature files (`proteinA` for `proteinA.pkl`).

**Prediction of monomers**:

```plaintext
proteinA
proteinB
proteinC,1-100
```

* Each line is a separate prediction.
* Lines like `proteinA` will trigger a prediction of the entire sequence.
* To predict specific residue ranges (e.g. the first 100 residues of proteinC), use the format `proteinC,1-100`.

**Prediction of complexes**:

```plaintext
proteinA;proteinB;proteinC
proteinB;proteinB
proteinB,4
proteinC,2;proteinA
proteinA,4,1-100;proteinB
```

* Use semicolons (`;`) to separate protein names within a complex.
* Instead of repeating the protein name for homo-oligomers, specify the number of copies after the protein name (e.g. `proteinB,4` for a tetramer).
* Combine residue ranges and homooligomer notation for specific predictions (e.g. `proteinA,4,1-100;proteinB`).

If you use `--fold_backend=alphafold3`, you can mix AlphaFold2 `.pkl` feature files with AlphaFold3 JSON feature files. `create_individual_features.py --data_pipeline=alphafold3` writes one JSON file per input sequence, using names such as `proteinB_af3_input.json`. In `protein_list.txt`, keep the full JSON filename, including the `.json` suffix. Bare names such as `proteinB` are interpreted as AlphaFold2-style pickle features (`proteinB.pkl`), so they will not resolve to `proteinB_af3_input.json`.

```plaintext
proteinA;proteinB_af3_input.json;RNA_af3_input.json
4Y25_af3_input.json;5T10_af3_input.json
```

For AF3 runs, `--monomer_objects_dir` should still point to the directory containing these feature files, i.e. the same directory passed as `--output_dir` during feature generation.

### Script Execution: Structure Prediction

To predict structures, activate the AlphaPulldown environment and run the script `run_multimer_jobs.py` as follows:

```bash
mamba activate AlphaPulldown
run_multimer_jobs.py \
  --mode=custom \
  --monomer_objects_dir=<dir that stores feature pickle files> \
  --data_dir=<path to alphafold data dir> \
  --protein_lists=<protein_list.txt> \
  --output_path=<path to output directory> \
  --num_cycle=<any number e.g. 3> \
  --num_predictions_per_model=1
```

Explanation of arguments:

* Instead of `<dir that stores feature pickle files>` provide the path to the directory containing the `.pkl` feature files generated in the [[first step](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#11-basic-run)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#11-basic-run). The path is the same as `--output_dir` for `create_individual_features.py`.
* Instead of `<protein_list.txt>` provide the path to a text file containing a list of protein combinations to be modeled.
* Instead of `<path to output directory>` provide a path where subdirectories containing the final structures will be saved.
* Instead of `<path to alphafold data dir>` provide a path to the directory containing a `params` directory with AlphaFold parameters (see [[0. Alphafold-databases](https://github.com/KosinskiLab/AlphaPulldown/wiki/Features-Database#installation)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Features-Database#installation) of the installation part). Sequence and PDB databases are not needed at this stage.
* `--num_cycle`: specifies the number of times the AlphaFold neural network will run, using the output of one cycle as input for the next. Increasing this number may improve the quality of the final structures (especially for large complexes), but it will also increase runtime.
* `--num_predictions_per_model`: specifies the number of predictions per model. The number of predicted structures is `N*5`. The default value is 1, which gives 5 structures.

> [!NOTE]
> **Flag name differences**: The two main scripts use different flag names for the same parameters:
>
> * `run_multimer_jobs.py` uses: `--data_dir`, `--output_path`, `--monomer_objects_dir`, `--alphalink_weight`
> * `run_structure_prediction.py` uses: `--data_directory`, `--output_directory`, `--features_directory`, `--data_directory` (for AlphaLink weights when `--fold_backend=alphalink`)
>
> **AlphaLink weights**: For the AlphaLink backend, `--data_directory` (in `run_structure_prediction.py`) or `--alphalink_weight` (in `run_multimer_jobs.py`) can point to either a directory containing weights files or a specific weights file (e.g. `AlphaLink-Multimer_SDA_v3.pt`).

> [!TIP]
> **Faster inference.** On NVIDIA GPUs of compute capability 8.0 or newer, add
> `--fast_kernels=auto` for fused GPU kernels: about 2x faster AlphaFold 2-Multimer and
> 1.1-2x faster AlphaFold 3. Compiled models are cached on disk by default, so repeated
> runs skip most of the compilation. Both need AlphaPulldown 2.10.0 or newer.

<details>
<summary>
Full list of arguments (FLAGS):
</summary>

* `--data_dir`: Path to params directory
* `--[no]dry_run`: Report number of jobs that would be run and exit without running them. Default is `False`.
* `--fold_backend`: Folding backend that should be used for structure prediction (default: `'alphafold2'`). Accepted values: `alphafold2`, `alphafold3`, `alphalink`. (`unifold` is disabled.)
* `--job_index`: Index of sequence in the FASTA file, starting from 1 (an integer)
* `--mode`: `<pulldown|all_vs_all|homo-oligomer|custom>`: choose the mode of running multimer jobs (default: `'pulldown'`)
* `--models_to_relax`: `<None|All|Best>`: which models to relax. Default is `None`, meaning no model will be relaxed
* `--monomer_objects_dir`: A list of directories where monomer objects are stored (a comma-separated list)
* `--oligomer_state_file`: Path to oligomer state files
* `--output_path`: Output directory where the region data is going to be stored
* `--protein_lists`: Protein list files (a comma-separated list)
* `--unifold_model_name` (UniFold is disabled): `<multimer_af2|multimer_ft|multimer|multimer_af2_v3|multimer_af2_model45_v3>`: choose UniFold model structure (default: `'multimer_af2'`)
* `--unifold_param`: Path to UniFold neural network weights (UniFold is disabled)
* `--alphalink_weight`: Path to AlphaLink neural network weights (for `run_multimer_jobs.py` only)
* `--[no]use_alphalink`: Whether AlphaLink models are going to be used. Default is `False`. Note: this flag is deprecated. Use `--fold_backend=alphalink` instead.
* `--[no]use_unifold`: Whether UniFold models are going to be used. Default is `False`. UniFold is disabled; the flag fails with an explanation.

`alphapulldown.scripts.run_structure_prediction`:

* `--[no]allow_resume`: Resume what an interrupted run left in the output directory (default: `True`). A finished fold is skipped; AlphaFold 2 continues from its last finished model and relaxation, AlphaFold 3 (from 2.11.0) from its last finished seed. Pass `--allow_resume=False` to predict everything again.
* `--[no]benchmark`: Run multiple JAX model evaluations to obtain a timing that excludes compilation time, which should be more indicative of the time required for inferencing many proteins
* `--[no]compress_result_pickles`: Whether the result pickles are going to be gzipped. Default is `False`
* `--crosslinks`: Path to crosslink information pickle for AlphaLink
* `--data_directory`: Path to directory containing model weights and parameters (for AlphaLink2, this should point to the AlphaLink weights file when using `--fold_backend=alphalink`)
* `--[no]debug_msas`: Write the MSAs the model is given, translated or processed, to each fold's `debug/` directory. Default is `False`
* `--[no]debug_templates`: Write the templates the model is given to each fold's `debug/templates/` directory. Default is `False`
* `--description_file`: Path to the text file with multimeric template instruction
* `--desired_num_msa`: A desired number of MSA rows to pad
* `--desired_num_res`: A desired number of residues to pad
* `--fast_kernels`: `<off|on|auto>`: fused GPU kernels for AlphaFold 2-Multimer and AlphaFold 3 on NVIDIA GPUs of compute capability 8.0+ (default: `off`). `auto` falls back to the standard code where the GPU cannot run them; `inference_kernels.json` records what ran. Also forwarded by `run_multimer_jobs.py`. AF2 pip installs need `pip install "alphapulldown[fast-kernels]"`
* `--features_directory`: Path to computed monomer features; repeat this option to specify a list of values
* `--fold_backend`: Folding backend that should be used for structure prediction (default: `'alphafold2'`). Accepted values: `alphafold2`, `alphafold3`, `alphalink`. (`unifold` is disabled.)
* `-i,--input`: Folds in format `[fasta_path:number:start-stop],`; repeat this option to specify a list of values
* `--jax_compilation_cache_dir`: Directory for JAX's persistent compile cache, so a new process loads compiled models instead of compiling them again (default: `$JAX_COMPILATION_CACHE_DIR`, else `~/.cache/alphapulldown/jax_compilation_cache`, kept under 10 GB). `none` turns it off. Also forwarded by `run_multimer_jobs.py`
* `--model_names`: Names of models to use, e.g. `model_2_multimer_v3` (default: all models)
* `--model_preset`: `<monomer|monomer_casp14|monomer_ptm|multimer>`: choose preset model configuration
* `--msa_depth`: Number of sequences to use from the MSA
* `--[no]msa_depth_scan`: Run predictions for each model with logarithmically distributed MSA depth
* `--[no]multimeric_template`: Whether to use multimeric templates
* `--[no]pair_msa`: Whether to pair MSAs when constructing multimer objects. Default is `True`. Pass `--pair_msa=False` to disable pairing (required when input features were generated with `--skip_msa=True`).
* `--num_cycle`: Number of recycles, defaults to 3
* `--num_predictions_per_model`: Number of predictions per model, defaults to 1
* `-o,--output_directory`: Path to output directory. Will be created if it does not exist
* `--path_to_mmt`: Path to directory with multimeric template mmCIF files
* `--protein_delimiter`: Delimiter for proteins of a single fold (default: `+`)
* `--random_seed`: The random seed for the data pipeline. By default this is randomly generated. Note that even if this is set, AlphaFold may still not be deterministic because processes like GPU inference are nondeterministic
* `--[no]remove_result_pickles`: Whether the result pickles are going to be removed after prediction (default: `False`)
* `--[no]skip_templates`: Do not use template features when modeling
* `--[no]use_ap_style`: Change output directory to include a description of the fold as seen in previous AlphaPulldown versions
* `--[no]use_gpu_relax`: Whether to run Amber relaxation on GPU. Default is `True`

</details>

### Output

The `run_multimer_jobs.py` script generates a set of directories for each specified protein complex. The full structure of the output directories is as follows:

```plaintext
<complex_name>/
    <complex_name>_PAE_plot_ranked_{0,1,2,3,4}.png
    ranked_{0,1,2,3,4}.pdb
    ranked_{0,1,2,3,4}.cif
    ranked_{0,1,2,3,4}.zip
    ranking_debug.json
    result_model_{1,2,3,4,5}_*.pkl
    timings.json
    confidence_model_{1,2,3,4,5}.json
    pae_model_{1,2,3,4,5}_ptm_pred_0.json
    unrelaxed_model_{1,2,3,4,5}_*.pdb
    alphapulldown/
        prediction.json
        inference_kernels.json
        feature_metadata/
    debug/
```

From 2.11.0, AlphaPulldown keeps its own files in two subdirectories beside AlphaFold's outputs. `alphapulldown/` holds the record `--allow_resume` reads (`prediction.json`), which kernels ran (`inference_kernels.json`), and the feature metadata of the inputs (`feature_metadata/`), which the ModelCIF files cite. `debug/` appears only with `--debug_msas` or `--debug_templates`. Earlier versions wrote these files at the top of the directory.

Please refer to the [[AlphaFold manual](https://github.com/google-deepmind/alphafold)](https://github.com/google-deepmind/alphafold) for more details on output files.

**Key files**:

* `ranked_{0,1,2,3,4}.cif`: structure files ranked from best to worst predicted quality in ModelCIF format.
* `<complex_name>_PAE_plot_ranked_{0,1,2,3,4}.png`: plots of predicted aligned errors (PAE) providing a visual representation of the structure's confidence.

> [!Caution]
> AlphaPulldown is designed for screening, so its default output does not relax structures. To relax the top-ranked structure (`ranked_0.pdb`), run AlphaPulldown with the `--models_to_relax=Best` flag, or use `--models_to_relax=All` to relax all models.

### Next step

Proceed to the next step [[3. Analysis and Visualization](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#3-analysis-and-visualization)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#3-analysis-and-visualization).

The results of structure predictions can be very large. To copy the cropped output results for storage, use the `truncate_pickles.py` script by following the instructions provided in [[Decrease the size of AlphaPulldown output](https://github.com/KosinskiLab/AlphaPulldown/wiki/Downstream-Analysis#decrease-the-size-of-alphapulldown-output)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Downstream-Analysis#decrease-the-size-of-alphapulldown-output).

Additionally, you can prepare the structures for deposition by creating `.cif` files containing all the necessary information about your predicted models. To do this, follow the instructions provided in [[Convert Models from PDB Format to ModelCIF Format](https://github.com/KosinskiLab/AlphaPulldown/wiki/Downstream-Analysis#convert-models-from-pdb-format-to-modelcif-format)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Downstream-Analysis#convert-models-from-pdb-format-to-modelcif-format).

## 2.2. Example run with SLURM (EMBL cluster)

If you run AlphaPulldown on a computer cluster, you may want to execute feature creation in parallel. Here, we provide an example suitable for a cluster that uses SLURM Workload Manager.

<details>
<summary>Details</summary>

### Input

For this step, you need an example input file: [`[custom_mode.txt](https://github.com/KosinskiLab/AlphaPulldown/blob/main/manuals/example_data/custom_mode.txt)`](https://github.com/KosinskiLab/AlphaPulldown/blob/main/manuals/example_data/custom_mode.txt) and feature (`.pkl`) files generated in the previous step [[1.2. Example run with SLURM (EMBL cluster)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#12-example-bash-scripts-for-slurm-embl-cluster)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#12-example-bash-scripts-for-slurm-embl-cluster).

### Script Execution

Create the `run_multimer_jobs_SLURM.sh` script and place the following code in it using vi, nano, or any other text editor. Replace input parameters with the appropriate arguments for the `run_multimer_jobs.py` script as described in [[Basic run](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#2-predict-structures-gpu-stage)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#2-predict-structures-gpu-stage) or any other type of run you intend to execute:

```bash
#!/bin/bash

# A typical run takes a couple of hours but may be much longer
#SBATCH --job-name=array
#SBATCH --time=2-00:00:00

# log files:
#SBATCH -e logs/run_multimer_jobs_%A_%a_err.txt
#SBATCH -o logs/run_multimer_jobs_%A_%a_out.txt

# qos sets priority
#SBATCH --qos=low

#SBATCH -p gpu
# lower-end GPUs might be sufficient for pairwise screens:
#SBATCH -C "gpu=2080Ti|gpu=3090"

# Reserve the entire GPU so no one else slows you down
#SBATCH --gres=gpu:1

# Limit the run to a single node
#SBATCH -N 1

# Adjust this depending on the node
#SBATCH --ntasks=8
#SBATCH --mem=64000

module load Mamba
mamba activate AlphaPulldown

MAXRAM=$(echo `ulimit -m` '/ 1024.0'|bc)
GPUMEM=`nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits|tail -1`
export XLA_PYTHON_CLIENT_MEM_FRACTION=`echo "scale=3;$MAXRAM / $GPUMEM"|bc`
export TF_FORCE_UNIFIED_MEMORY='1'

# CUSTOMIZE THE FOLLOWING SCRIPT PARAMETERS FOR YOUR SPECIFIC TASK:
run_multimer_jobs.py \
  --mode=custom \
  --monomer_objects_dir=<dir that stores feature pickle files> \
  --protein_lists=<protein_list.txt> \
  --output_path=<path to output directory> \
  --num_cycle=<any number e.g. 3> \
  --data_dir=/scratch/AlphaFold_DBs/2.3.2/ \
  --num_predictions_per_model=1 \
  --job_index=$SLURM_ARRAY_TASK_ID
```

Make the script executable by running:

```bash
chmod +x run_multimer_jobs_SLURM.sh
```

Next, for `custom` mode, execute the following commands, replacing `<protein_list.txt>` with the path to your protein combinations file:

```bash
mkdir -p logs
# Count the number of jobs corresponding to the number of sequences:
count=`grep -c "" <protein_list.txt>` # count lines even if the last one has no end of line
sbatch --array=1-$count example_data/run_multimer_jobs_SLURM.sh
```

For [`pulldown` mode](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#23-pulldown-mode) with two files (for more files, create `count3`, `count4`, etc. variables and add them as a multiplier to the product):

```bash
mkdir -p logs
# Count the number of jobs corresponding to the number of sequences:
count1=`grep -c "" <protein_list1.txt>` # count lines even if the last one has no end of line
count2=`grep -c "" <protein_list2.txt>` # count lines even if the last one has no end of line
count=$(( $count1 * $count2 ))
sbatch --array=1-$count example_data/run_multimer_jobs_SLURM.sh
```

For [`all_vs_all` mode](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#24-all-versus-all-mode):

```bash
mkdir -p logs
# Count the number of jobs corresponding to the number of sequences:
count1=`grep -c "" <protein_list.txt>` # count lines even if the last one has no end of line
count=$(( $count1 * ( $count1 + 1) / 2 ))
sbatch --array=1-$count example_data/run_multimer_jobs_SLURM.sh
```

### Output and the next step

The [[output](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#output-3)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#output-3) and [[next step](https://chatgpt.com/c/69cd0ef1-9d44-8395-8b8b-dc79759a2bc1#next-step-4)](#next-step-4) are the same as those for [[2.1. Basic Run](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run).

</details>

## 2.3. Pulldown mode

Instead of manually typing all combinations of proteins, AlphaPulldown provides two different modes of automatic generation of such combinations.

<details>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./manuals/AP_modes_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="./manuals/AP_modes.png">
  <img alt="Shows an illustrated sun in light mode and a moon with stars in dark mode." src="./manuals/AP_modes.png">
</picture>

### Multiple-input "pulldown" mode

This mode allows you to provide two or more lists of proteins that will generate all combinations of proteins from one list with all proteins from another list. If you want to emulate *in silico* pulldown of some hypothetical proteinA bait against proteins B-G, you can use two `protein_list.txt` files.

The first `protein_list1.txt`:

```plaintext
proteinA
```

The second `protein_list2.txt`:

```plaintext
proteinB
proteinC
proteinD
proteinE
proteinF
proteinG
```

This results in the following protein combinations: A-B, A-C, A-D, A-E, A-F, A-G.

You can add a third `protein_list3.txt`:

```plaintext
proteinX
proteinZ
```

The resulting models will contain proteins A-B-X, A-B-Z, A-C-X, A-C-Z, and so on.

In fact, you can provide as many files as you wish; the number of combinations you will get is the product of the numbers of lines in the input files.

Lines in the files do not necessarily have to be single proteins. Input files follow the same rules as described for [[2.1 Basic run](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run). They can contain several protein names, indicate a number of oligomers, and have residue ranges.

To run `run_multimer_jobs.py` in `pulldown` mode, use the following script:

```bash
run_multimer_jobs.py \
  --mode=pulldown \
  --monomer_objects_dir=<dir that stores feature pickle files> \
  --protein_lists=<protein_list1.txt>,<protein_list2.txt> \
  --output_path=<path to output directory> \
  --data_dir=<path to AlphaFold data directory> \
  --num_cycle=<any number e.g. 3>
```

Compared to [[2.1 Basic run](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run), this example differs in:

* `--mode=pulldown`, which defines the run mode.
* Instead of `<protein_list1.txt>,<protein_list2.txt>`, provide the paths to the files containing the list of protein combinations to be modeled.

</details>

## 2.4. All versus All mode

In this mode, AlphaPulldown takes lines from the input `protein_list.txt` file and generates all possible combinations of these lines. It is useful when you have a set of proteins and want to find out which interact with which.

<details>

If you provide the following list of proteins:

```plaintext
proteinA
proteinB
proteinC
proteinD
proteinE
```

The resulting models will be all possible combinations of proteins A-A, A-B, A-C, A-D, A-E, B-B, B-C, B-D, B-E, C-C, C-D, and so on.

> [!Caution]
> The number of predictions rapidly increases with the number of lines in the input `protein_list.txt`.

Lines in files do not necessarily have to be single proteins. Input files follow the same rules as described for [[2.1 Basic run](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run). They can contain several protein names, indicate a number of oligomers, and have residue ranges.

To run `run_multimer_jobs.py` in `all_vs_all` mode, use the following script:

```bash
run_multimer_jobs.py \
  --mode=all_vs_all \
  --monomer_objects_dir=<dir that stores feature pickle files> \
  --protein_lists=<protein_list.txt> \
  --output_path=<path to output directory> \
  --data_dir=<path to AlphaFold data directory> \
  --num_cycle=<any number e.g. 3>
```

Compared to [[2.1 Basic run](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run), this example differs in:

* `--mode=all_vs_all`, which defines the run mode.

### Output and the next step

The [[output](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#output-3)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#output-3) and [[next step](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#next-step-4)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#next-step-4) are the same as those for [[2.1. Basic Run](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run).

</details>

## 2.5. Run with Custom Templates (TrueMultimer)

If you have experimental models that you want to integrate into the AlphaFold pipeline to guide modeling, you can do so using custom multimeric databases created on the fly.

<details>

### Input

This step requires the feature files (`.pkl`) generated with custom templates during the [[first step](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#14-run-with-custom-templates-truemultimer)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#14-run-with-custom-templates-truemultimer). Additionally, you'll need to provide a list of protein combinations in `protein_list.txt` that you intend to predict.

### Script Execution for TrueMultimer Structure Prediction

Run the script `run_multimer_jobs.py` as described in [[2.1. Basic Run](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run) but with the flag `--multimeric_template=True`.

> [!Note]
> To increase the impact of the custom templates on the final prediction (making the model more similar to the template), you can decrease the influence of the MSA by specifying the MSA depth with the `--msa_depth=<number>` flag.

Alternatively, if you have not generated feature files with a custom template but have feature files from [[1.1. Basic Run](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#11-basic-run)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#11-basic-run) or features with different templates, you can provide those feature files in combination with the `templates` directory containing custom templates and `description.csv` as outlined in [[1.4. Run with Custom Templates (TrueMultimer)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#14-run-with-custom-templates-truemultimer)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#14-run-with-custom-templates-truemultimer). Then templates will be taken from the provided template files and rewritten in the features `.pkl` files on the fly, whereas the MSA features will be taken directly from the original feature files.

> [!Warning]
> This mode is faster, but less accurate and works only if template sequences are nearly identical to the query sequence. It is recommended to use this mode only if you know what you are doing.

To run the script `run_multimer_jobs.py` in the fast mode you need to specify features, new templates, and a description file by adding the following flags:

* `--path_to_mmt=<path to template directory>`: path to your templates directory with custom template files in PDB or CIF format. Same as for [[1.4. Run with Custom Templates (TrueMultimer)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#14-run-with-custom-templates-truemultimer)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#14-run-with-custom-templates-truemultimer)
* `--description_file=<description.csv>`: path to the description file. Same as for [[1.4. Run with Custom Templates (TrueMultimer)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#14-run-with-custom-templates-truemultimer)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#14-run-with-custom-templates-truemultimer)
* `--multimeric_template=True`

### Output and the next step

The [[output](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#output-3)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#output-3) and [[next step](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#next-step-4)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#next-step-4) are the same as those for [[2.1. Basic Run](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run).

</details>

## 2.6. Run with crosslinking data (AlphaLink2)

As [Stahl et al., 2024](https://www.nature.com/articles/s41467-024-51771-2) showed, integrating cross-link data with AlphaFold can improve modeling quality in some challenging cases. AlphaPulldown therefore integrates the [[AlphaLink2](https://github.com/Rappsilber-Laboratory/AlphaLink2/tree/main)](https://github.com/Rappsilber-Laboratory/AlphaLink2/tree/main) pipeline, allowing users to combine cross-link data with AlphaFold Multimer inference without recalculating MSAs from scratch.

> **Cite:** If you use AlphaLink2, please remember to cite:
> Stahl, K., Warneke, R., Demann, L. et al. Modelling protein complexes with crosslinking mass spectrometry and deep learning. Nat Commun 15, 7866 (2024). [https://doi.org/10.1038/s41467-024-51771-2](https://doi.org/10.1038/s41467-024-51771-2)

Before using it, install AlphaLink2 as described [[here](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#04-installation-for-cross-link-input-data-by-alphalink2-optional)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#04-installation-for-cross-link-input-data-by-alphalink2-optional).

> **Important:** AlphaLink2 requires a PyTorch-based environment, which is different from the JAX-based environment used for AlphaFold. Make sure you have installed AlphaLink2 in the correct environment as described in the installation section.

<details>

### Input

Besides feature (`.pkl`) files generated in [[1.1. Basic Run](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#11-basic-run)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#11-basic-run), you need to prepare cross-link input data.

As instructed by [[AlphaLink2](https://github.com/Rappsilber-Laboratory/AlphaLink2/tree/main)](https://github.com/Rappsilber-Laboratory/AlphaLink2/tree/main), information for cross-linked residues between two proteins, for example inter-protein crosslinks A->B at 1,50 and 30,80 with `FDR=20%`, should look like:

```plaintext
{'proteinA': {'proteinB': [(1, 50, 0.2), (30, 80, 0.2)]}}
```

Intra-protein crosslinks follow the same format:

```plaintext
{'proteinA': {'proteinA': [(5, 20, 0.2)]}}
```

The keys in these dictionaries should match your pickle files created in the [[first step of AlphaPulldown](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#11-basic-run)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#11-basic-run). For example, you should already have `proteinA.pkl` and `proteinB.pkl`.

These dictionaries should be stored in `.pkl.gz` files and provided to AlphaPulldown in the next step. You can use the script from [[AlphaLink2](https://github.com/Rappsilber-Laboratory/AlphaLink2/tree/main)](https://github.com/Rappsilber-Laboratory/AlphaLink2/tree/main) to prepare these pickle files.

> **Warning!** The dictionaries are 0-indexed, i.e. residues start from 0.

### Run with AlphaLink2 prediction via AlphaPulldown

Within the same conda environment, run in e.g. `custom` mode.

**Recommended approach (using `--fold_backend`):**

**Option 1: Point to a directory containing weights files**

```bash
run_multimer_jobs.py --mode=custom \
--num_predictions_per_model=1 \
--output_path=/scratch/user/output/models \
--data_dir=/scratch/AlphaFold_DBs/2.3.2/ \
--protein_lists=custom.txt \
--monomer_objects_dir=/scratch/user/output/features \
--job_index=$SLURM_ARRAY_TASK_ID \
--fold_backend=alphalink \
--alphalink_weight=/scratch/AlphaFold_DBs/alphalink_weights/ \
--crosslinks=/path/to/crosslinks.pkl.gz
```

**Option 2: Point directly to a weights file**

```bash
run_multimer_jobs.py --mode=custom \
--num_predictions_per_model=1 \
--output_path=/scratch/user/output/models \
--data_dir=/scratch/AlphaFold_DBs/2.3.2/ \
--protein_lists=custom.txt \
--monomer_objects_dir=/scratch/user/output/features \
--job_index=$SLURM_ARRAY_TASK_ID \
--fold_backend=alphalink \
--alphalink_weight=/scratch/AlphaFold_DBs/alphalink_weights/AlphaLink-Multimer_SDA_v3.pt \
--crosslinks=/path/to/crosslinks.pkl.gz
```

**Alternative approach (using deprecated flags):**

```bash
run_multimer_jobs.py --mode=custom \
--num_predictions_per_model=1 \
--output_path=/scratch/scratch/user/output/models \
--data_dir=/g/alphafold/AlphaFold_DBs/2.3.0/ \
--protein_lists=custom.txt \
--monomer_objects_dir=/scratch/user/output/features \
--job_index=$SLURM_ARRAY_TASK_ID \
--use_alphalink=True \
--alphalink_weight=/scratch/AlphaFold_DBs/alphalink_weights/AlphaLink-Multimer_SDA_v3.pt \
--crosslinks=/path/to/crosslinks.pkl.gz
```

The other modes provided by AlphaPulldown work in the same way.

**Note:** If you want to use `run_structure_prediction.py` directly with AlphaLink2, use this format.

**Option 1: Point to a directory containing weights files**

```bash
run_structure_prediction.py \
--input="proteinA:1:1-100+proteinB:1:1-150" \
--output_directory=/scratch/user/output/models \
--data_directory=/scratch/AlphaFold_DBs/alphalink_weights/ \
--features_directory=/scratch/user/output/features \
--fold_backend=alphalink \
--crosslinks=/path/to/crosslinks.pkl.gz
```

**Option 2: Point directly to a weights file**

```bash
run_structure_prediction.py \
--input="proteinA:1:1-100+proteinB:1:1-150" \
--output_directory=/scratch/user/output/models \
--data_directory=/scratch/AlphaFold_DBs/alphalink_weights/AlphaLink-Multimer_SDA_v3.pt \
--features_directory=/scratch/user/output/features \
--fold_backend=alphalink \
--crosslinks=/path/to/crosslinks.pkl.gz
```

> [!NOTE]
> **AlphaLink weights**: When using the AlphaLink backend, the `--data_directory` (for `run_structure_prediction.py`) or `--alphalink_weight` (for `run_multimer_jobs.py`) parameter can point to either:
>
> 1. A directory containing AlphaLink weights files (e.g. `/path/to/alphalink_weights/` containing `AlphaLink-Multimer_SDA_v?.pt`)
> 2. A specific AlphaLink weights file (e.g. `/path/to/AlphaLink-Multimer_SDA_v3.pt`)
>
> The backend will automatically search for expected weights files (`AlphaLink-Multimer_SDA_v2.pt` or `AlphaLink-Multimer_SDA_v3.pt`) in the directory if a directory is provided.

### Output and the next step

The [[output](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#output-3)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#output-3) and [[next step](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#next-step-4)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#next-step-4) are the same as those for [[2.1. Basic Run](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#21-basic-run).

</details>

## 2.7. Generate AlphaFold Server batch JSON

`generate_alphafold_server_json.py` converts an AlphaPulldown protein list into batch JSON files ready for submission to the [AlphaFold Server](https://alphafoldserver.com/) web UI. This lets you prepare large screens without locally running any GPU inference.

### Script Execution

```bash
mamba activate AlphaPulldown
generate_alphafold_server_json.py \
  --protein_lists <list1.txt> [<list2.txt> ...] \
  --monomer_objects_dir <features_dir> [<dir2> ...] \
  --output_path <jobs.json> \
  --mode pulldown
```

The script reads sequences from the feature pickles in `--monomer_objects_dir` so that it can populate the AlphaFold Server payload correctly. Output files are automatically split when more than `--jobs_per_file` jobs are generated (AlphaFold Server currently accepts up to 100 jobs per file).

Full list of arguments:

* `--protein_lists`: One or more AlphaPulldown protein list files (same format as `run_multimer_jobs.py`).
* `--monomer_objects_dir`: One or more directories containing monomer feature pickles.
* `--output_path`: Output JSON path. If more than `--jobs_per_file` jobs are generated, files are numbered automatically (e.g. `jobs_1.json`, `jobs_2.json`, …).
* `--mode`: Job generation mode — `pulldown` (default), `all_vs_all`, `homo-oligomer`, or `custom`.
* `--oligomer_state_file`: Path to the oligomer-state file, required when `--mode=homo-oligomer`.
* `--model_seeds`: Comma-separated list of AlphaFold Server seeds. Leave empty to let the server assign seeds automatically.
* `--job_index`: Export only a single job by its 1-based index. Export all jobs when omitted.
* `--jobs_per_file`: Maximum jobs per output file (default: `100`).

### Example

```bash
generate_alphafold_server_json.py \
  --protein_lists baits.txt preys.txt \
  --monomer_objects_dir ./features/ \
  --output_path af_server_jobs.json \
  --mode pulldown \
  --jobs_per_file 100
```

If more than 100 combinations are produced, the script writes `af_server_jobs_1.json`, `af_server_jobs_2.json`, etc. Upload each file separately to the AlphaFold Server batch submission page.

## 2.8. Predict several folds in one process

`run_structure_prediction.py` loads the model, compiles it, predicts one fold and exits.
For many short predictions that setup dominates: on AlphaFold2 a 90-residue monomer
measured ~605 s, of which only ~46 s was inference and the rest was model loading and
XLA compilation, repeated for every fold.

`run_structure_prediction_batch.py` keeps one process alive across several folds, so
that cost is paid once per batch instead of once per fold. Every fold stays independent -
this is not a way to merge chains into one complex.

<details>

### Input

A JSONL manifest, one line per fold:

```json
{"job_id": "P0A9N0", "input": "P0A9N0", "output_directory": "out/P0A9N0"}
{"job_id": "P0AAM3", "input": "P0AAM3", "output_directory": "out/P0AAM3"}
```

`input` uses the same syntax as `--input` for a single prediction, so complexes and
ranges work (`proteinA+proteinB`, `proteinC:1-100`). Relative `output_directory` paths
are resolved against the manifest's own directory, so a manifest and its outputs can be
moved together.

### Script execution

```bash
run_structure_prediction_batch.py \
  --manifest=<manifest.jsonl> \
  --output_directory=<dir to save predictions> \
  --data_directory=<path to model weights> \
  --features_directory=<dir with features> \
  --fold_backend=alphafold2
```

Flags otherwise match `run_structure_prediction.py`.

### What to expect

* **Failures are isolated per fold.** A fold with a missing or corrupt feature file is
  reported and the rest continue; the command exits non-zero with a summary. The limit
  is ordinary Python exceptions - a native CUDA/XLA abort or a backend left unusable
  cannot be contained and may stop the batch.
* **AlphaFold2 compiles per input shape.** Folds of different lengths each trigger a
  fresh compilation, so a mixed batch saves little. For multimers, padding every fold to
  one shape with `--desired_num_res` restores the benefit: four dimers of 176/192/225/260
  residues took 2609 s unpadded and 871 s padded, against 2363 s one fold at a time.
  `--desired_num_msa` is optional and defaults to each fold's own depth.
  Padding applies to multimers only.
* **A persistent compile cache is worth having either way.** Setting
  `--jax_compilation_cache_dir` took the same AF2 fold from ~605 s to ~174 s even one
  fold per process. Point it at node-local storage: on some network filesystems XLA's
  autotune cache write fails with `Device or resource busy` and aborts the process
  during compilation.

Under AlphaPulldownSnakemake this is all handled by `batch_size` in `config.yaml`; the
manifest and the padding flags are generated for you.

</details>

# 3. Analysis and Visualization

The resulting predictions from [[step 2](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#2-predict-structures-gpu-stage)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#2-predict-structures-gpu-stage) can be used directly as they are. However, for systematic evaluation and ranking of predictions, you can use an interactive [[Jupyter Notebook](https://jupyter.org/)](https://jupyter.org/) and/or a table with model scores.

## Create Jupyter Notebook

Go to the model output directory from [[step 2](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#2-predict-structures-gpu-stage)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#2-predict-structures-gpu-stage).

```bash
cd <models_output_dir>
```

Then run the script in the activated conda environment:

```bash
mamba activate AlphaPulldown
create_notebook.py --cutoff=5.0 --output_dir=<models_output_dir>
```

* `--cutoff`: checks the value of PAE between chains. In the case of multimers, the analysis program will create the notebook only from models with inter-chain PAE values smaller than the cutoff. Increase this parameter if you miss predictions in your notebook (e.g. `50`).
* `--output_dir`: directory where predicted models are stored; in this example this is `.`.
* `--pae_figsize`: figure size of the PAE plot, default is `50`.

This command will generate an `output.ipynb`, which you can open using JupyterLab. JupyterLab is installed with AlphaPulldown. To view the notebook, launch it with:

```bash
jupyter-lab output.ipynb
```

### Next step

For usage of the Jupyter Notebook, refer to the [[Downstream analysis](https://github.com/KosinskiLab/AlphaPulldown/wiki/Downstream-Analysis)](https://github.com/KosinskiLab/AlphaPulldown/wiki/Downstream-Analysis) section of this manual.

## Create Results table

Making a CSV table with structural properties and scores requires the download of the singularity image `fold_analysis.sif`. Please refer to the installation [instruction](https://github.com/KosinskiLab/AlphaPulldown/wiki/Run-AlphaPulldown-Python-Command-Line-Interface#03-installation-for-the-downstream-analysis-tools).

To execute the singularity image (i.e. the sif file) run:

```bash
singularity exec \
    --no-home \
    --bind </path/to/output/dir/with/predictions>:/mnt \
    <path to your downloaded image>/fold_analysis.sif \
    run_get_good_pae.sh \
    --output_dir=/mnt \
    --cutoff=10
```

`cutoff` is to check the value of PAE between chains. In the case of multimers, the analysis program will create the notebook only from models with inter-chain PAE values smaller than the cutoff. If you do not want to filter out the models use very high cutoff e.g. `--cutoff=100`.

### Next step

For usage of the Results table, refer to the [Downstream analysis](https://github.com/KosinskiLab/AlphaPulldown/wiki/Downstream-Analysis) section of this manual.

## Diagnostics Plots

`plot_diagnostics.py` generates ColabFold-style diagnostic figures directly from AlphaPulldown feature pickles or prediction directories. It is useful for quickly inspecting MSA quality before running GPU prediction, or for reviewing model confidence after prediction.

```bash
mamba activate AlphaPulldown
plot_diagnostics.py <inputs> [--output_dir <dir>] [--dpi 100]
```

The script auto-detects the input type:

| Input | Output |
|-------|--------|
| Feature pickle (`.pkl`, `.pkl.gz`, `.pkl.xz`) | ColabFold-style **MSA coverage plot** (`<stem>_msa_coverage.png`) |
| Directory containing `features.pkl` | Same MSA coverage plot, named after the directory |
| Prediction directory with `result*.pkl` files | **PAE** (`_pae.png`), **pLDDT** (`_plddt.png`), and **distogram / contact map** (`_distogram.png`) |

Multiple inputs can be provided at once:

```bash
# Inspect MSA coverage for a single protein's features
plot_diagnostics.py proteinA.pkl --output_dir plots/

# Inspect all models in a prediction directory
plot_diagnostics.py ./predictions/proteinA_and_proteinB/ --output_dir plots/

# Mix feature files and prediction directories in one call
plot_diagnostics.py proteinA.pkl ./predictions/proteinA_and_proteinB/ --output_dir plots/
```

Chain boundaries are automatically drawn as dashed lines on the distogram / contact map when chain metadata is available.

## Interaction Network

`plot_interaction_network.py` visualises protein interaction data as a network graph. Edges are drawn from any score table that exposes `jobs`, a numeric score column (default `iptm_ptm`), and optionally an `interface` (chain-pair like `A_B`) and `average_interface_pae` column. This includes both the [Create Results table](#create-results-table) output (`predictions_with_good_interpae.csv`) and CSVs produced by [**AlphaJudge**](https://github.com/KosinskiLab/AlphaJudge), which uses the same column conventions.

The default view focuses on high-confidence interactions (`--min_score 0.7`) and caps the number of plotted edges (`--max_edges 300`) so large screens do not turn into unreadable hairballs. Use `--min_score 0.0` only when you explicitly want to include every aggregated edge.

```bash
mamba activate AlphaPulldown
plot_interaction_network.py <input_csv> <output_plot> \
  [--score_column iptm_ptm] \
  [--min_score 0.7] \
  [--max_pae <float>] \
  [--label_top_n 60] \
  [--max_edges 300] \
  [--title "Interaction Network"] \
  [--edges_out edges.csv] \
  [--nodes_out nodes.csv] \
  [--dpi 150] \
  [--seed 0]
```

* `input_csv`: Score CSV (e.g. `predictions_with_good_interpae.csv`).
* `output_plot`: Output image path (PNG or PDF).
* `--score_column`: Column used for edge weight, colour and filtering (default: `iptm_ptm`).
* `--min_score`: Minimum score for an interaction to appear (default: `0.7`). Use `0.0` to include every aggregated interaction.
* `--max_pae`: Optional maximum `average_interface_pae` filter.
* `--label_top_n`: Number of top-ranked nodes that receive a text label (default: `60`). Nodes are ranked by degree and then by best score, so the most-connected and highest-confidence proteins are labelled first. **All other nodes are still drawn**, just without a text label, to keep dense plots legible. Set `--label_top_n 0` to hide all labels, or pass a larger value (e.g. `--label_top_n 1000`) to label every node in a small network.
* `--max_edges`: Maximum number of strongest aggregated edges to plot after `--min_score` / `--max_pae` filtering (default: `300`). Edges that are dropped to honour this cap are reported on `stderr`. Set `--max_edges 0` to disable the cap.
* `--edges_out`: Optional path to save the aggregated edge table as CSV (recommended for inspecting exact per-pair scores).
* `--nodes_out`: Optional path to save a per-node degree and best-score summary as CSV.
* `--seed`: Random seed for the spring layout (default: `0`).

### Visual encoding

* **Edges** are coloured on a viridis scale by the selected `--score_column`, with line thickness also scaling with score. A colorbar on the right shows the score range covered by the plot. Edges are intentionally **not labelled in the plot** — for exact per-edge scores, use `--edges_out` and inspect the CSV.
* **Nodes** all use the same neutral fill so colour is reserved for edge confidence. Node size scales with degree (number of high-confidence partners), and proteins with self-interactions are highlighted by an additional outer ring whose radius scales with the self-interaction score.
* **Layout**: each connected component is laid out independently with a spring layout; two-node components render as tidy horizontal pairs. Components are tiled in a grid and sorted so that larger and stronger components appear first (top-left).
* Only the top `--label_top_n` proteins (by degree, then by best score) receive a text label. This is by design: labelling every node in a 200-node screen produces an unreadable plot. Increase the value for small networks, or set it to `0` to hide labels entirely.

### Recommended workflow

1. Run with the defaults first to get an overview of the high-confidence interactions.
2. Always pass `--edges_out edges.csv` so you have the underlying score table to consult — the plot is for triage, the CSV is the source of truth.
3. Tighten `--min_score` (e.g. `0.75`) or add `--max_pae 10` if you still see noise. Loosen them only when you need to recover borderline interactions.
4. For small focused subsets, raise `--label_top_n` (or unset `--max_edges`) so the plot stays informative without clipping.

### Example

```bash
plot_interaction_network.py \
  predictions_with_good_interpae.csv \
  interaction_network.png \
  --max_pae 10 \
  --edges_out edges.csv \
  --nodes_out nodes.csv
```

<br>
