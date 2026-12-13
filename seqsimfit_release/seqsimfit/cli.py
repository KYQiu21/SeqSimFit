"""Command-line interface for the SeqSimFit Python API."""
from __future__ import annotations

import time
import argparse
import csv
import json
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

from . import SequenceSimulator, read_fasta, write_fasta


def _read_config(path: Path) -> tuple[dict, dict]:
    with path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict) or set(config) != {"simulator", "run"}:
        raise ValueError("Config must contain exactly 'simulator' and 'run' objects.")
    options, run = config["simulator"], config["run"]
    if not isinstance(options, dict) or not isinstance(run, dict):
        raise ValueError("'simulator' and 'run' must be objects.")
    options = dict(options)
    if ("start_seq" in options) == ("start_fasta" in options):
        raise ValueError("Specify exactly one of start_seq and start_fasta.")
    if "start_fasta" in options:
        sequences = read_fasta(options.pop("start_fasta"))
        if len(sequences) != 1:
            raise ValueError("start_fasta must contain exactly one sequence.")
        options["start_seq"] = sequences[0]
    if not isinstance(options.get("scorer_configs"), list) or not options["scorer_configs"]:
        raise ValueError("Provide at least one entry in scorer_configs.")
    for scorer in options["scorer_configs"]:
        if not isinstance(scorer, dict) or not scorer.get("name") or not scorer.get("mode"):
            raise ValueError("Every scorer must specify name and mode.")
        if str(scorer["mode"]).lower() in {"callable", "custom"}:
            raise ValueError("Python callable scorers require the Python API.")
    if "custom_allowed_mutations" in options and options["custom_allowed_mutations"] is not None:
        options["custom_allowed_mutations"] = {
            int(k): v for k, v in options["custom_allowed_mutations"].items()
        }
    options.setdefault("verbose", False)
    if set(run) - {"steps", "replicates", "max_proposals"} or "steps" not in run:
        raise ValueError("run requires steps; optional keys: replicates, max_proposals.")
    run = {"replicates": 1, **run}
    for key in ("steps", "replicates", "max_proposals"):
        if key in run and (type(run[key]) is not int or run[key] < (1 if key == "replicates" else 0)):
            raise ValueError(f"Invalid integer value for run.{key}.")
    return options, run


def _write_json(path: Path, data: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def _write_trajectory(directory: Path, simulator: SequenceSimulator) -> None:
    analysis = simulator.analyze()
    proxy_names = sorted(analysis.proxies)
    component_names = sorted(analysis.component_fitness)
    headers = [f"step_{i}" for i in range(len(analysis.sequences))]
    write_fasta(analysis.sequences, directory / "trajectory.fasta", headers=headers)
    with (directory / "trajectory.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["step", "sequence", "mutation", "identity_to_start", "fitness"]
                        + [f"proxy:{n}" for n in proxy_names]
                        + [f"fitness:{n}" for n in component_names])
        mutations = {event.step: event.label for event in analysis.mutations}
        for i, sequence in enumerate(analysis.sequences):
            writer.writerow([i, sequence, mutations.get(i, ""), analysis.identity_to_start[i],
                             analysis.fitness[i]]
                            + [analysis.proxies[n][i] for n in proxy_names]
                            + [analysis.component_fitness[n][i] for n in component_names])
    with (directory / "site_substitution_counts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["position_1based", "substitution_count"])
        writer.writerows(enumerate(analysis.site_substitution_counts, start=1))


def _run(config_path: Path, output: Path) -> int:
    options, run = _read_config(config_path)
    # Use a new directory to prevent accidental overwriting of previous runs.
    output.mkdir(parents=True, exist_ok=False)
    _write_json(output / "resolved_config.json", {"simulator": options, "run": run,
                                                 "working_directory": str(Path.cwd()),
                                                 "seqsimfit_version": _version()})
    print("Initializing fitness models...", flush=True)

    init_start = time.perf_counter()
    simulator = SequenceSimulator(**options)

    print(
        f"Model initialization completed in "
        f"{time.perf_counter() - init_start:.1f} seconds.",
        flush=True,
    )
    summaries = []
    for i in range(1, run["replicates"] + 1):
        if i > 1:
            simulator.restart()
            print(
                f"Running replicate {i}/{run['replicates']}...",
                flush=True,
            )
        result = simulator.simulate(step=run["steps"], max_proposals=run.get("max_proposals"))
        directory = output / f"replicate_{i:04d}"
        directory.mkdir()
        _write_trajectory(directory, simulator)
        summary = {"replicate": i, **asdict(result), "acceptance_rate": result.acceptance_rate}
        _write_json(directory / "summary.json", summary)
        summaries.append(summary)
        _write_json(output / "summary.json", summaries)
        print(f"Replicate {i}: {result.accepted_steps}/{run['steps']} accepted; "
              f"{result.proposals} proposals ({result.terminated_by})", flush=True)
    return 0 if all(s["accepted_steps"] == run["steps"] for s in summaries) else 1


def _version() -> str:
    try:
        return version("seqsimfit")
    except PackageNotFoundError:
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="seqsimfit", description="Fitness-constrained protein sequence simulation.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {_version()}")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="Run simulations from a JSON config.")
    run_parser.add_argument("--config", type=Path, required=True, help="JSON configuration; relative input paths are relative to the working directory.")
    run_parser.add_argument("--outdir", type=Path, required=True, help="New output directory (must not already exist).")
    args = parser.parse_args(argv)
    try:
        return _run(args.config, args.outdir)
    except (ValueError, TypeError, OSError, ImportError) as exc:
        print(f"seqsimfit: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
