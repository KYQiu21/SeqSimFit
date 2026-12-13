# SeqSimFit — Python API and advanced usage

The SeqSimFit package exposes a unified simulator for protein sequence evolution under single or composite fitness objectives. For a general introduction, command-line quick start and model installation instructions, see the [project README](https://github.com/KYQiu21/SeqSimFit) and [backend guide](https://github.com/KYQiu21/SeqSimFit/blob/main/BACKENDS.md).

## Installation and import

From the cloned repository root:

```bash
python -m pip install ./seqsimfit_release
```

Or install directly from GitHub:

```bash
python -m pip install "git+https://github.com/KYQiu21/SeqSimFit.git@main#subdirectory=seqsimfit_release"
```

```python
from seqsimfit import SequenceSimulator, seq_simulator
```

The legacy flat-module imports (e.g. `from simulator import seq_simulator`) are also retained for compatibility. Prefer importing from `seqsimfit` for new scripts. The core requires NumPy; configure the optional dependencies and external models for your chosen backend separately.

## 1. Single model using the legacy constructor

```python
from seqsimfit import SequenceSimulator

sim = SequenceSimulator(
    start_seq=sequence,
    evaluation_mode="dca",
    J_matrix_path="J.h5",
    H_matrix_path="H.h5",
    ref_ratio=0.5,
    beta=1.0,
    Ne=100,
    seed=1,
    verbose=False,
)

result = sim.simulate(step=500)  # 500 requested accepted substitutions
print(result.final_sequence, result.acceptance_rate)
```

Here `sequence` is a user-provided amino-acid sequence compatible with the supplied DCA matrices. For new scripts, the explicit `scorer_configs` interface below provides more flexibility.

## 2. ProGen2 + ProteinMPNN

```python
from seqsimfit import SequenceSimulator

sim = SequenceSimulator(
    start_seq=sequence,
    scorer_configs=[
        {
            "name": "progen",
            "mode": "progen",
            "weight": 0.5,
            "ref_ratio": 0.5,
            "model_path": "/models/progen2-small",
            "tokenizer_path": "/repos/progen/progen2/tokenizer.json",
            "repo_path": "/repos/progen/progen2/models",
            "device": "cuda",
        },
        {
            "name": "mpnn",
            "mode": "proteinmpnn",
            "weight": 0.5,
            "ref_ratio": 0.5,
            "model_path": "/repos/ProteinMPNN/vanilla_model_weights/v_48_020.pt",
            "pdb_path": "structure.pdb",
            "repo_path": "/repos/ProteinMPNN",
            "score_chains": ["A"],
            "device": "cuda",
        },
    ],
    mutation_space="unlimited",
    seed=1,
)
```

The paths above are illustrative. Adjust them for your installation, and use `device="cpu"` (and `fp16=False` for ProGen2) for CPU execution. Every scorer has a unique name. By default weights are normalized, and each scorer has its own proxy-to-fitness transformation. Multiple instances of the same scorer type are allowed.

## 3. Two ProteinMPNN backbones

```python
sim = SequenceSimulator(
    start_seq=sequence,
    scorer_configs=[
        {
            "name": "mpnn_fold1",
            "mode": "proteinmpnn",
            "weight": 0.7,
            "ref_ratio": 0.5,
            "model_path": mpnn_checkpoint,
            "pdb_path": "fold1.pdb",
            "repo_path": mpnn_repo,
            "score_chains": ["A"],
        },
        {
            "name": "mpnn_fold2",
            "mode": "proteinmpnn",
            "weight": 0.3,
            "ref_ratio": 0.5,
            "model_path": mpnn_checkpoint,
            "pdb_path": "fold2.pdb",
            "repo_path": mpnn_repo,
            "score_chains": ["A"],
        },
    ],
)
```

Use a common starting sequence and consistent position mapping for both backbones. The two fixed-backbone profiles are evaluated separately for each proposed sequence.

## 4. Tied dimer + another backbone

```python
sim = SequenceSimulator(
    start_seq=monomer_sequence,
    scorer_configs=[
        {
            "name": "tied_dimer",
            "mode": "proteinmpnn",
            "weight": 0.5,
            "model_path": mpnn_checkpoint,
            "pdb_path": "homodimer.pdb",
            "repo_path": mpnn_repo,
            "designed_chains": ["A", "B"],
            "tied_chains": ["A", "B"],
            "score_chains": ["A", "B"],
            "combine_chains": "sum_log_probs",
        },
        {
            "name": "alternative_fold",
            "mode": "proteinmpnn",
            "weight": 0.5,
            "model_path": mpnn_checkpoint,
            "pdb_path": "alternative.pdb",
            "repo_path": mpnn_repo,
            "score_chains": ["A"],
        },
    ],
)
```

The selected chain profiles must correspond to the same monomer positions and have the same length as the starting sequence. The single simulated sequence is evaluated against the combined, renormalized profile.

## 5. ESM-IF reproducibility versus NLL scoring

```python
# Reproduce historical scoring
legacy_options = {"name": "esmif", "mode": "esmif", "score_mode": "legacy_probability"}

# Recommended for a new experiment
nll_options = {"name": "esmif", "mode": "esmif", "score_mode": "nll"}
```

These are scorer fragments; provide the checkpoint, PDB and chain ID as well. ESM-IF may require the compatibility handling described in the [backend guide](https://github.com/KYQiu21/SeqSimFit/blob/main/BACKENDS.md).

## 6. Tree simulation

```python
# `tree` can be an ete3 Tree/TreeNode or any object exposing .name, .dist, .children.
sequences = sim.simulate_on_tree(
    tree,
    mutation_rate=1.0,
    minimum_branch_steps=0,
)
branch_diagnostics = sim.last_tree_branch_results
```

Sibling branches are generated from cloned parent states, including cloned Rosetta poses. The simulator returns to the root state after the tree run. A tree parser such as ete3 is optional and installed separately; tree simulation is currently exposed through the Python API rather than a dedicated CLI subcommand.

## 7. Replicates and simulation results

```python
trajectories = []
for replicate in range(5):
    sim.restart()
    result = sim.simulate(step=100, max_proposals=100000)
    trajectories.append(tuple(sim.accepted_seq_list))
    print(result.terminated_by, result.accepted_steps, result.proposals)
```

`simulate()` advances the current trajectory by additional accepted substitutions, subject to proposal limits. `restart()` restores the initial seed state and clears the trajectory history without reloading the models or resetting the random-number stream. A fixed seed helps reproducibility under the same software and compute environment. For Rosetta, do not restart with an arbitrary sequence without its corresponding structural state.

### Main result attributes

A structured result is returned by `simulate()`. These historical attributes are also updated:

- `updated_seq`
- `updated_fitness`
- `updated_energy_dict`
- `updated_component_fitness_dict`
- `accepted_seq_list`
- `accpeted_seq_fitness_list` (legacy misspelling retained)
- `accpeted_seq_energy_list` (legacy name retained)
- `all_step`: proposed mutations since restart
- `complete_step`: accepted substitutions since restart

## 8. Mutation spaces

Use `mutation_space="unlimited"` for the standard 20 amino acids. `"msa"` restricts proposed residues to those observed at each aligned column and requires `msa_path`. `"binary"` requires a same-length `target_seq` and restricts positions to residues found in the start and target sequences. `"custom"` accepts a zero-based position-to-residue mapping in `custom_allowed_mutations`. `"lg"` uses the supplied `lg_matrix` for LG-based proposals. See the simulator and utilities for the precise input requirements.

## 9. Trajectory analysis (v1.1)

SeqSimFit includes backend-independent trajectory analyses. Every accepted mutation is recorded in `simulator.accepted_mutation_list`, and the complete accepted history can be summarized directly:

```python
analysis = sim.analyze()

analysis.identity_to_start
analysis.hamming_to_start
analysis.site_substitution_counts
analysis.fitness
analysis.proxies
analysis.component_fitness
```

The same analysis can be applied to a plain list of sequences:

```python
from seqsimfit import analyze_trajectory
analysis = analyze_trajectory(sequence_trajectory)
```

### Amino-acid distributions and alignment divergence

```python
from seqsimfit import alignment_kl_divergence, read_fasta

natural_msa = read_fasta("natural_alignment.fasta")
kl = alignment_kl_divergence(
    reference_sequences=natural_msa,
    simulated_sequences=sim.accepted_seq_list,
    normalization="mean",
)

print(kl.aggregate)
print(kl.sitewise)
```

The direction is `D_KL(natural || simulated)`. Reference-column non-gap occupancy is used as the site weight. `normalization="sum"` reports the weighted sum written in the manuscript; `"mean"` reports the weighted mean across occupied sites and is usually easier to compare across proteins. Ensure that the reference and simulated alignments have corresponding columns.

### Site-rate recovery

```python
from seqsimfit import correlate_site_rates

simulated_rates = analysis.site_substitution_counts
comparison = correlate_site_rates(simulated_rates, reference_rates)
print(comparison.coefficient)
```

`site_substitution_counts` counts every accepted event, including reversions. The exploratory distinct-residue statistic remains available under the more accurate name `site_residue_diversity`.

### Empirical substitution model

```python
from seqsimfit import estimate_substitution_model, compare_exchangeability

model = estimate_substitution_model(trajectories)
print(model.counts)
print(model.rate_matrix)
print(model.exchangeability)

comparison = compare_exchangeability(model, lg_exchangeability)
print(comparison.coefficient)
```

The estimated off-diagonal rates use `q_ij = N_ij / S_i` and are normalized to unit expected substitution rate. Symmetric exchangeabilities can be compared with LG- or DCA-derived reference matrices over amino-acid pairs. Provide reference matrices with the matching amino-acid order.

### Select a sequence at a target identity

```python
from seqsimfit import first_state_at_identity

step, sequence, observed_identity = first_state_at_identity(
    sim.accepted_seq_list,
    target_identity=0.5,
)
```

This is useful for endpoint molecular evaluation at a matched evolutionary distance.

## Dependencies and citation

Backends load their optional dependencies lazily. See the [backend installation guide](https://github.com/KYQiu21/SeqSimFit/blob/main/BACKENDS.md) for model-specific requirements and the validation scope. Cite the [SeqSimFit preprint](https://doi.org/10.64898/2026.10.26.761958) and the external models used in your experiments.
