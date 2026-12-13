# SeqSimFit

**Protein sequence evolution under programmable fitness constraints**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1DCDmWv99yDNn1it0vc_cwNzru5DqK_Pp)
[![Preprint](https://img.shields.io/badge/bioRxiv-preprint-red)](https://doi.org/10.64898/2026.10.26.761958)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

SeqSimFit is a framework for simulating protein sequence evolution under fitness objectives derived from protein sequence models, structure-conditioned models, statistical models and molecular energy functions. Multiple objectives can be combined with user-defined weights to investigate how individual and competing constraints affect the exploration of protein sequence space.

The framework proposes single amino-acid substitutions, evaluates them using the specified fitness objective and accepts or rejects them according to a chosen fixation model. It supports replicate trajectories, restricted mutation spaces, simulations along phylogenetic trees (Python API), and analyses of the resulting evolutionary trajectories.

## Choose how to use SeqSimFit

| Interface | Recommended for |
| --- | --- |
| [Interactive Google Colab notebook](https://colab.research.google.com/drive/1DCDmWv99yDNn1it0vc_cwNzru5DqK_Pp) | Exploring the framework without configuring a local environment; interactive simulations and visualization |
| Command-line interface (CLI) | Local and HPC simulations, batch experiments and reusable JSON configurations |
| [Python API](seqsimfit_release/README.md) | Custom objectives, advanced mutation spaces, tree simulations and trajectory analysis |

## Installation

Python 3.10 or later is required; Python 3.11 is recommended as a starting point for local installations. The core package requires only NumPy. Install the dependencies for the fitness model(s) you intend to use separately (see the [backend installation guide](BACKENDS.md)).

```bash
conda create -n seqsimfit python=3.11 -y
conda activate seqsimfit
python -m pip install "git+https://github.com/KYQiu21/SeqSimFit.git@main#subdirectory=seqsimfit_release"
seqsimfit --help
seqsimfit --version
```

Alternatively, to obtain the example structures and configurations alongside the source:

```bash
git clone https://github.com/KYQiu21/SeqSimFit.git
cd SeqSimFit
python -m pip install ./seqsimfit_release
```

For GPU-backed models, install a PyTorch build compatible with your GPU driver and platform using the [official PyTorch instructions](https://pytorch.org/get-started/locally/). On HPC systems, run model inference on an allocated compute node.

## Fitness backends

| Model | `mode` | Objective / required input |
| --- | --- | --- |
| ProteinMPNN | `proteinmpnn` | Fixed-backbone sequence compatibility; PDB, model checkpoint and code |
| ProGen2 | `progen` | Autoregressive sequence likelihood; model checkpoint, tokenizer and code |
| ESM-2 | `esm2` | Masked language-model sequence scoring; model name |
| ESM-IF1 | `esmif` | Structure-conditioned sequence scoring; PDB, chain and checkpoint |
| DCA | `dca` | Statistical energy; family-specific coupling and field matrices |
| PyRosetta | `rosetta` | Molecular energy; a relaxed PDB matching the starting sequence |
| Custom Python function | `callable` | User-defined scalar scoring function (Python API only) |

Models are loaded only when selected. The core installation does not download all model checkpoints or install all optional dependencies. See [BACKENDS.md](BACKENDS.md) for model-specific requirements, compatibility notes and configuration fields.

## Quick start: command line

The following example uses the provided 1XD6 monomer and ProteinMPNN. Run all commands in the cloned **SeqSimFit repository root** (the directory containing this README).

```bash
# CPU example; for GPU use the appropriate PyTorch installation instead.
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install scipy
git clone https://github.com/dauparas/ProteinMPNN.git ../ProteinMPNN

# Run a small smoke test: two trajectories, ten accepted substitutions each.
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
seqsimfit run --config seqsimfit_release/examples/proteinmpnn.json --outdir results_mpnn
```

The example uses a small effective population size (`Ne=1`) for fast testing, not as a recommended parameter for biological studies. Adjust the configuration for your research question. To reuse an existing ProteinMPNN installation, edit `repo_path` and `model_path` in the JSON file. Use a new output directory for each run.

### Configuration

Every simulation configuration contains two JSON objects, `simulator` and `run`. Specify either `start_seq` (amino-acid sequence) or `start_fasta` (a FASTA containing exactly one sequence), not both. `scorer_configs` is a list of independently named objectives; the same backend may appear more than once.

```json
{
  "simulator": {
    "start_fasta": "seed.fasta",
    "scorer_configs": [
      {
        "name": "mpnn",
        "mode": "proteinmpnn",
        "weight": 1.0,
        "ref_ratio": 0.5,
        "beta": 1.0,
        "repo_path": "../ProteinMPNN",
        "model_path": "../ProteinMPNN/vanilla_model_weights/v_48_020.pt",
        "pdb_path": "seed.pdb",
        "score_chains": ["A"],
        "device": "auto"
      }
    ],
    "Ne": 100,
    "model": "birthdeath",
    "mutation_space": "unlimited",
    "seed": 42,
    "step_limit": 100000
  },
  "run": {
    "steps": 100,
    "replicates": 5,
    "max_proposals": 100000
  }
}
```

This illustrative configuration expects user-provided `seed.fasta` and `seed.pdb`. In contrast, the bundled quick-start configuration includes the starting sequence and references the bundled PDB.

- `steps` counts **accepted substitutions**, not proposals; step 0 is the starting sequence.
- `step_limit` and optional `max_proposals` impose proposal ceilings. A trajectory may terminate before the requested number of accepted substitutions.
- `replicates` defaults to 1. Models are initialized once and each replicate starts from the original seed state; the random-number stream advances between replicates.
- `weight` sets the contribution of an objective to combined fitness. Weights are normalized by default; `ref_ratio` and `beta` control each proxy-to-fitness transformation. See the [API guide](seqsimfit_release/README.md) and paper for details.
- `verbose: true` enables per-proposal diagnostics. Otherwise the CLI reports basic progress and replicate summaries.
- Relative input paths are interpreted relative to the **current working directory**, not the directory of the JSON file. Absolute paths are also accepted.

### Example configurations

The [examples directory](seqsimfit_release/examples/) includes the following configurations. All use paths relative to the repository root and require the corresponding backend to be configured first. The DCA and PyRosetta examples are templates requiring user-supplied inputs. All bundled JSON examples are short smoke-test configurations with `Ne=1`; adjust population size, trajectory length, and fitness parameters for research simulations.

| Example | Scenario |
| --- | --- |
| [`proteinmpnn.json`](seqsimfit_release/examples/proteinmpnn.json) | Single fixed-backbone objective (1XD6) |
| [`dual_proteinmpnn.json`](seqsimfit_release/examples/dual_proteinmpnn.json) | Two backbone objectives (1J8I and 2JP1), with different weights |
| [`mixed_mpnn_progen.json`](seqsimfit_release/examples/mixed_mpnn_progen.json) | Combined ProteinMPNN and ProGen2 objectives |
| [`tied_homodimer.json`](seqsimfit_release/examples/tied_homodimer.json) | Combined chain profiles for the 1JFZ homodimer |
| [`progen2.json`](seqsimfit_release/examples/progen2.json) | ProGen2-small sequence objective |
| [`esm2.json`](seqsimfit_release/examples/esm2.json) | ESM-2 sequence objective |
| [`esmif.json`](seqsimfit_release/examples/esmif.json) | ESM-IF1 fixed-coordinate objective |
| [`dca.json`](seqsimfit_release/examples/dca.json) | Family-specific DCA model (user-supplied parameters) |
| [`rosetta.json`](seqsimfit_release/examples/rosetta.json) | Rosetta energy objective (user-supplied relaxed structure) |

To combine objectives, simply add entries to `scorer_configs` with unique names, weights and model-specific options. For example, two ProteinMPNN entries can reference alternative folds of the same starting sequence, or one ProteinMPNN entry can be combined with ProGen2.

### Output files

```text
results_mpnn/
├── resolved_config.json
├── summary.json
├── replicate_0001/
│   ├── trajectory.fasta
│   ├── trajectory.csv
│   ├── site_substitution_counts.csv
│   └── summary.json
└── replicate_0002/
    └── ...
```

| File | Contents |
| --- | --- |
| `resolved_config.json` | Effective configuration passed to the simulator, run options, working directory and package version |
| `summary.json` | Per-replicate start/end sequences, fitness, raw proxies, accepted steps, proposals, acceptance rate and termination reason |
| `trajectory.fasta` | Initial sequence followed by all accepted sequence states, in order |
| `trajectory.csv` | Step, sequence, accepted mutation, identity to start, combined fitness, and per-objective proxy and fitness columns |
| `site_substitution_counts.csv` | One-based residue position and number of accepted substitutions, including reversions |

The CLI returns exit status `0` when all requested trajectories complete, `1` when at least one reaches a proposal ceiling before completing, and `2` for handled input/setup errors. Completed and proposal-limited trajectories are written to disk; interruption during a replicate is not a checkpoint/resume mechanism.

## Python API

The same core simulator is available directly from Python. The following self-contained example requires no external fitness model:

```python
from seqsimfit import SequenceSimulator

simulator = SequenceSimulator(
    start_seq="ACDEFGHIK",
    scorer_configs=[{
        "name": "toy",
        "mode": "callable",
        "score_fn": lambda sequence: float(sequence.count("A")),
        "reference_value": 2.0,
    }],
    Ne=1,
    seed=42,
    verbose=False,
)
result = simulator.simulate(step=10)
analysis = simulator.analyze()
print(result.final_sequence)
print(analysis.identity_to_start)
```

The [Python API guide](seqsimfit_release/README.md) describes multi-model simulation, tied-chain profiles, phylogenetic tree simulation, historical compatibility and trajectory analysis (site substitution counts, amino-acid frequencies, KL divergence, empirical substitution matrices and more).

## Reproducibility and validation

The core package and CLI installation were tested in a fresh Python 3.11 environment on Linux. CPU-based smoke tests covered single ProteinMPNN, dual-backbone ProteinMPNN, and ProteinMPNN + ProGen2 simulations, replicate handling, result export, repeatability under a fixed configuration and proposal-limited termination. This is not a guarantee of identical floating-point results across hardware, dependency versions or every backend combination.

For reproducible studies, record the SeqSimFit Git commit or release, dependency versions, external model code revisions and checkpoint versions, input files, configuration, seed and compute device. Model-specific environment instructions and validation scope are described in [BACKENDS.md](BACKENDS.md).

Run the existing package tests from a cloned repository:

```bash
python -m pip install pytest
cd seqsimfit_release
python -m pytest
```

## Citation and license

If you use SeqSimFit in your research, please cite the accompanying preprint:

**Simulating protein evolution with programmable fitness objectives derived from modern protein models.** bioRxiv (2026). [https://doi.org/10.64898/2026.10.26.761958](https://doi.org/10.64898/2026.10.26.761958).

SeqSimFit is released under the [MIT License](LICENSE). External model code, checkpoints and PyRosetta are subject to their own licenses and terms; please also cite the models used in your experiments.

Questions and bug reports are welcome through [GitHub Issues](https://github.com/KYQiu21/SeqSimFit/issues). Please include the configuration (without credentials), software versions and relevant error messages.
