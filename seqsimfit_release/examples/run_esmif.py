"""Optional compatibility launcher for legacy fair-esm ESM-IF checkpoints.

Use only with trusted official checkpoints and trusted external model code.
This does not modify the installed packages or the SeqSimFit core.
"""
from __future__ import annotations

import os


def main() -> int:
    import biotite.structure as structure

    if not hasattr(structure, "filter_backbone"):
        structure.filter_backbone = structure.filter_peptide_backbone

    # fair-esm's older checkpoint loader does not explicitly set weights_only.
    # The official checkpoint includes configuration objects, not just tensors.
    variable = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    previous = os.environ.get(variable)
    os.environ[variable] = "1"
    try:
        from seqsimfit.cli import main as cli_main
        return cli_main()
    finally:
        if previous is None:
            os.environ.pop(variable, None)
        else:
            os.environ[variable] = previous


if __name__ == "__main__":
    raise SystemExit(main())
