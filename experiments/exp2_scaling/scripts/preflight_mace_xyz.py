#!/usr/bin/env python3
"""Check every XYZ species against a MACE checkpoint and make a small parity input."""

from __future__ import annotations

import argparse
from pathlib import Path

from ase.data import atomic_numbers
from dynamis_model.nnp.mace import load_raw_mace_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xyz", type=Path)
    parser.add_argument("--model-family", choices=["off", "mp"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--sample-out", type=Path)
    parser.add_argument("--sample-atoms", type=int, default=512)
    args = parser.parse_args()
    if args.sample_out and args.sample_atoms < 2:
        parser.error("--sample-atoms must be at least 2")

    seen: set[int] = set()
    sample: list[str] = []
    with args.xyz.open(encoding="utf-8") as stream:
        count = int(stream.readline().strip())
        comment = stream.readline().rstrip("\n")
        for index in range(count):
            line = stream.readline()
            if not line:
                raise ValueError(f"XYZ ended after {index} of {count} atoms")
            token = line.split(maxsplit=1)[0]
            seen.add(int(token) if token.isdigit() else atomic_numbers[token])
            if len(sample) < args.sample_atoms:
                sample.append(line)
        if any(line.strip() for line in stream):
            raise ValueError("XYZ contains extra data after its declared atom count")

    model = load_raw_mace_model(args.model_family, args.model, device="cpu")
    supported = {int(z) for z in model.atomic_numbers.detach().cpu().tolist()}
    missing = sorted(seen - supported)
    print(f"{args.xyz}: atoms={count} elements={sorted(seen)} supported={sorted(supported)}")
    if missing:
        raise ValueError(f"{args.model_family} model cannot represent atomic numbers {missing}")
    if args.sample_out:
        args.sample_out.parent.mkdir(parents=True, exist_ok=True)
        with args.sample_out.open("w", encoding="utf-8") as out:
            out.write(f"{len(sample)}\n{comment}\n")
            out.writelines(sample)
        print(f"Wrote representative parity input: {args.sample_out} ({len(sample)} atoms)")


if __name__ == "__main__":
    main()
