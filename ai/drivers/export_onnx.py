"""Export the promoted MuFu run into checkpoints/onnx."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from baseline.benchmark import resolve_run_dir
from mufu.export_onnx import export_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--opset", choices=(18, 20), type=int, default=18)
    parser.add_argument("--expanded-gine", action="store_true")
    args = parser.parse_args()
    run_dir = args.run_dir or resolve_run_dir()
    print(
        export_bundle(
            run_dir / "checkpoints",
            opset=args.opset,
            expanded_gine=args.expanded_gine,
        )
    )


if __name__ == "__main__":
    main()
