"""Translate the published ``chemeleon_mp.pt`` into the checkpoint that ships with the library.

The published file (Zenodo record 15460715) is verified against its SHA-256, translated into
this library's parameter names and bond column order, and written as ``weights.safetensors``
and ``config.yaml``. Run without ``--output-directory`` it rewrites the shipped checkpoint
under ``molecular_mpnn/pretrained/chemeleon``; the result is byte for byte the same on every
run, so a rerun leaves the repository unchanged::

    uv run python scripts/convert_chemeleon_checkpoint.py \
        --checkpoint /some/scratch/download/chemeleon_mp.pt

With ``--download-directory`` instead of ``--checkpoint`` the file is fetched first.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from molecular_mpnn import (
    SHIPPED_CHEMELEON_CHECKPOINT_DIRECTORY,
    CheckpointError,
    ChemeleonCheckpoint,
    download_chemeleon_checkpoint,
    write_chemeleon_checkpoint,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--checkpoint", type=Path, help="the downloaded chemeleon_mp.pt"
    )
    source.add_argument(
        "--download-directory",
        type=Path,
        help="fetch chemeleon_mp.pt from Zenodo into this directory first",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=SHIPPED_CHEMELEON_CHECKPOINT_DIRECTORY,
        help="where weights.safetensors and config.yaml go (default: the shipped checkpoint)",
    )
    arguments = parser.parse_args()

    try:
        checkpoint = (
            ChemeleonCheckpoint(path=arguments.checkpoint)
            if arguments.checkpoint is not None
            else download_chemeleon_checkpoint(arguments.download_directory)
        )
        written = write_chemeleon_checkpoint(checkpoint, arguments.output_directory)
    except CheckpointError as error:
        print(f"conversion failed: {error}", file=sys.stderr)
        return 1
    print(f"wrote {written.weights_path}")
    print(f"  SHA-256 {written.manifest.weights.sha256}")
    print(f"wrote {written.config_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
