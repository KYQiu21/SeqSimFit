# Fitness backend installation and configuration

SeqSimFit installs only its lightweight core by default. Configure the models needed for a particular experiment, ideally in a dedicated Python environment. The examples below assume Linux and Python 3.11, with the working directory set to the cloned SeqSimFit repository root. See the [main README](README.md) for the core installation.

**Validation scope.** ProteinMPNN and ProGen2 (including their combination) were tested through the CLI on Linux/CPU in a fresh Python 3.11 environment. The interactive notebook has its own environment setup; in particular, its ESM-IF setup was updated for a recent Colab PyTorch/CUDA change. The local ESM-2, ESM-IF, DCA and PyRosetta installation recipes below are guidance, not claims of fresh end-to-end CLI validation. Dependency availability varies by platform and date.

## 1. PyTorch and compute devices

For CPU:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

For CUDA, use the [PyTorch installation selector](https://pytorch.org/get-started/locally/) to choose a compatible build. If using ESM-IF, check PyG wheel compatibility before selecting a PyTorch version (see section 5).

In each neural scorer configuration, `device` may be `"cpu"`, `"cuda"`, `"cuda:0"` or `"auto"` (CUDA if available, otherwise CPU). Select devices per scorer; do not rely on the top-level `device` to override explicit scorer options. On CPU, avoid oversubscribing threads. On HPC, match thread settings to your allocation. A single-thread CPU test can use `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.

## 2. ProteinMPNN

**Tested through the CLI (Linux/CPU).** Install PyTorch as above, plus SciPy. Clone the [official ProteinMPNN repository](https://github.com/dauparas/ProteinMPNN) alongside SeqSimFit:

```bash
python -m pip install scipy
git clone https://github.com/dauparas/ProteinMPNN.git ../ProteinMPNN
```

Use the official checkpoint included in that repository, for example `vanilla_model_weights/v_48_020.pt`. Set the path to the Python code directory containing `protein_mpnn_utils.py` and the path to the checkpoint explicitly. Example scorer:

```json
{
  "name": "mpnn",
  "mode": "proteinmpnn",
  "repo_path": "../ProteinMPNN",
  "model_path": "../ProteinMPNN/vanilla_model_weights/v_48_020.pt",
  "pdb_path": "seqsimfit_input_example/1XD6.pdb",
  "score_chains": ["A"],
  "device": "auto"
}
```

The scorer computes a conditional log-probability profile during initialization and uses that fixed profile during simulation. The initial sequence must correspond to the modeled positions. For a new PDB, use ProteinMPNN's parser to inspect its sequence:

```bash
PYTHONPATH=../ProteinMPNN python - <<'PY'
from protein_mpnn_utils import parse_PDB
entry = parse_PDB("seqsimfit_input_example/1XD6.pdb")[0]
print(entry["seq_chain_A"])
PY
```

Resolve missing residues, non-standard amino acids and alignment/chain numbering mismatches before simulation. For two alternative backbones, configure two uniquely named scorers. For a tied homodimer, use `designed_chains`, `tied_chains` and `score_chains` (e.g. `["A", "B"]`), with equal-length chains corresponding to the monomer sequence. `combine_chains: "sum_log_probs"` sums the selected chain log-profiles and renormalizes; `"mean_log_probs"` averages them before renormalizing. See the [dual](seqsimfit_release/examples/dual_proteinmpnn.json) and [homodimer](seqsimfit_release/examples/tied_homodimer.json) examples.

## 3. ProGen2

**Tested through the CLI (Linux/CPU), including ProteinMPNN + ProGen2.** Install PyTorch and the dependency versions used in the Colab setup and Raven smoke test:

```bash
python -m pip install transformers==4.37.2 tokenizers==0.15.2 accelerate==0.27.2
git clone https://github.com/salesforce/progen.git ../progen
mkdir -p ../progen/progen2/checkpoints/progen2-small
wget https://storage.googleapis.com/sfr-progen-research/checkpoints/progen2-small.tar.gz \
    -O ../progen/progen2/checkpoints/progen2-small.tar.gz
tar -xzf ../progen/progen2/checkpoints/progen2-small.tar.gz \
    -C ../progen/progen2/checkpoints/progen2-small
find ../progen/progen2/checkpoints/progen2-small -name config.json
```

The archive may unpack into a nested directory. Set `model_path` to the actual directory containing `config.json` and the checkpoint weights. The code import path is specifically `progen2/models`, not the top-level repository. Example scorer:

```json
{
  "name": "progen",
  "mode": "progen",
  "repo_path": "../progen/progen2/models",
  "tokenizer_path": "../progen/progen2/tokenizer.json",
  "model_path": "../progen/progen2/checkpoints/progen2-small",
  "device": "cpu",
  "fp16": false
}
```

Adjust `model_path` if the checkpoint was extracted into a nested directory (also adjust it in the bundled JSON examples). Use only checkpoints from sources you trust. On CPU use `fp16: false`; for CUDA choose precision appropriate to the model and hardware. Larger checkpoints can be used by specifying their directory. See [ProGen2](https://github.com/salesforce/progen/tree/main/progen2), [single-model example](seqsimfit_release/examples/progen2.json) and [mixed-model example](seqsimfit_release/examples/mixed_mpnn_progen.json).

## 4. ESM-2

Install PyTorch and [fair-esm](https://github.com/facebookresearch/esm):

```bash
python -m pip install fair-esm==2.0.0
```

Example scorer:

```json
{
  "name": "esm2",
  "mode": "esm2",
  "model_name": "esm2_t6_8M_UR50D",
  "device": "auto"
}
```

The model name corresponds to a loader in `esm.pretrained`. The checkpoint is downloaded automatically if not already cached; network access is needed for the initial download. Other options include `esm2_t12_35M_UR50D`, `esm2_t30_150M_UR50D` and `esm2_t33_650M_UR50D`. Masked sequence scoring can be computationally expensive; start with short smoke tests and consider a GPU for larger experiments. See [esm2.json](seqsimfit_release/examples/esm2.json).

## 5. ESM-IF1

ESM-IF uses `fair-esm==2.0.0` and geometric dependencies. Its binary extension `torch_scatter` must match the installed PyTorch, CUDA build, Python version and platform. Consult the [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) and [wheel index](https://data.pyg.org/whl/) before installing. Do not mix wheels built for different PyTorch/CUDA versions.

The [Colab notebook](https://colab.research.google.com/drive/1DCDmWv99yDNn1it0vc_cwNzru5DqK_Pp) includes the environment compatibility handling and is recommended if local configuration is inconvenient.

### Local environment

The following is an illustrative CPU recipe for Linux x86-64/Python 3.11, using a PyTorch version for which a matching `torch_scatter` wheel is listed. It has not been run end-to-end in the local CLI validation. Prefer a supported, compatible PyTorch build for your platform and use the matching index instead of blindly installing these versions on a GPU system.

```bash
# Prefer a separate environment for ESM-IF.
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-index torch_scatter \
    -f https://data.pyg.org/whl/torch-2.6.0+cpu.html
python -m pip install fair-esm==2.0.0 'biotite>=1.0' torch_geometric
mkdir -p ../esmif_models
wget https://dl.fbaipublicfiles.com/fair-esm/models/esm_if1_gvp4_t16_142M_UR50.pt \
    -O ../esmif_models/esm_if1_gvp4_t16_142M_UR50.pt
```

On recent Biotite versions, fair-esm references the removed name `filter_backbone`; the Colab notebook restores the name using `filter_peptide_backbone` before importing ESM-IF. Furthermore, PyTorch 2.6 and later default to restricted checkpoint deserialization, while the official legacy ESM-IF checkpoint contains configuration objects. The included [`run_esmif.py`](seqsimfit_release/examples/run_esmif.py) launcher reproduces the relevant notebook compatibility handling for a local CLI process:

```bash
python seqsimfit_release/examples/run_esmif.py \
    run --config seqsimfit_release/examples/esmif.json --outdir results_esmif
```

**Security:** this launcher enables legacy checkpoint loading in its process. Run it only with trusted official checkpoints and trusted external model code; do not use it to load unverified model files. See [PyTorch serialization documentation](https://docs.pytorch.org/docs/stable/notes/serialization.html). If using an ESM-IF-compatible environment that does not require the workarounds, the ordinary `seqsimfit run` command is sufficient.

Example scorer:

```json
{
  "name": "esmif",
  "mode": "esmif",
  "model_path": "../esmif_models/esm_if1_gvp4_t16_142M_UR50.pt",
  "pdb_path": "seqsimfit_input_example/1XD6.pdb",
  "chain_id": "A",
  "score_mode": "nll",
  "device": "auto"
}
```

`score_mode: "nll"` is recommended for new experiments. The legacy `"legacy_probability"` mode is retained for reproducing historical scoring. The starting sequence length must match the extracted chain coordinates. See [esmif.json](seqsimfit_release/examples/esmif.json).

## 6. DCA

DCA requires a separately fitted family-specific model; SeqSimFit consumes these parameters rather than training a DCA model. Install the optional dependencies:

```bash
python -m pip install h5py biopython
```

Example scorer:

```json
{
  "name": "dca",
  "mode": "dca",
  "J_matrix_path": "J.h5",
  "H_matrix_path": "H.h5",
  "reference_source": "start_seq"
}
```

The HDF5 datasets must be named `J` and `H` respectively, with coupling array shape `(L, L, q, q)` and field array shape `(L, q)`, where `L` is the sequence/alignment length and `q` the number of encoded states. The scorer uses the alphabet order `ACDEFGHIKLMNPQRSTVWY` followed by gap (`-`) for 21-state models. Check that the input matrices use this order, the expected upper-triangular coupling indexing, and the same column mapping as the starting sequence; convert external parameters as necessary. See [fitness.py](seqsimfit_release/seqsimfit/fitness.py) for the energy convention.

The reference proxy can be taken from the starting sequence (`start_seq`) or the first aligned sequence (`msa_first`, with scorer-level `msa_path`). If restricting proposed residues to an MSA, use the top-level simulator options `mutation_space: "msa"` and `msa_path`. DCA is not included in the interactive Colab workflow. The [DCA JSON template](seqsimfit_release/examples/dca.json) requires a user-provided single-sequence FASTA and parameter files.

## 7. PyRosetta

Obtain PyRosetta from the [official download page](https://www.pyrosetta.org/downloads) and follow its installation and licensing instructions for your platform. Its license is separate from SeqSimFit's MIT license. The input must be an appropriately prepared/relaxed structure whose PyRosetta pose sequence exactly matches the starting sequence; do not assume any arbitrary PDB can be used unchanged.

Example scorer:

```json
{
  "name": "rosetta",
  "mode": "rosetta",
  "pdb_path": "relaxed.pdb",
  "pack_radius": 10.0,
  "scorefxn_name": "beta_nov16_cart"
}
```

Rosetta uses a stateful pose, updated upon accepted substitutions. Replicate restarts restore the seed state. For arbitrary sequence/pose changes, use the Python API and respect its state consistency restrictions. See the [Rosetta template](seqsimfit_release/examples/rosetta.json).

## Troubleshooting and reproducibility

- `ModuleNotFoundError`: check the selected backend's dependencies and model code path. `python -m pip` should refer to the active environment.
- PDB/sequence length errors: confirm the chain identifiers, unresolved residues and actual sequence returned by the backend parser.
- `torch_scatter` has no matching distribution or undefined symbols: compare Python, torch, CUDA and platform against the exact available wheels; use a compatible separate environment rather than compiling blindly.
- Long initial silence: ProteinMPNN profile generation and model checkpoint loading can take time. The CLI reports initialization and replicate progress; use `verbose: true` for proposal-level output. Limit excessive CPU threading on shared compute systems.
- A proposal limit is not necessarily a failure of model loading: the CLI saves completed and limited trajectories and returns status 1 when the requested number of accepted substitutions is not reached.

Record the output configuration alongside `python -m pip freeze`, the SeqSimFit commit, external model code commits and checkpoint identifiers. A seed alone is not sufficient for bitwise reproducibility across environments.
