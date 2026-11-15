"""Verify every deployed method's private weight inventory without loading torch."""
import argparse
import json
from pathlib import Path

from rs_tool_contracts.execution import ToolFailure
from rs_tool_contracts.method_runtime import verify_weights


METHODS = ("PolyWorld", "ASD", "DRNet", "P2Net", "RoofMapNet", "SAM-Road", "Prithvi-EO", "RoofMaterial", "DamageTriage", "MSTAR-SCA-CoNet", "HiFRD-SegFormer", "TornadoNet", "FLAIR", "Pix2Poly", "SatMAE", "DPA", "FMoW", "SGGToolkit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--method", action="append", choices=METHODS,
                        help="Validate only the selected method; may be repeated.")
    args = parser.parse_args()
    reports = []
    for method in (args.method or METHODS):
        try:
            files = verify_weights(method, repo=args.repo)
            reports.append({"method": method, "status": "verified", "components": len(files),
                            "size_bytes": sum(path.stat().st_size for path in files.values())})
        except (ToolFailure, OSError, ValueError) as error:
            reports.append({"method": method, "status": "error", "error": str(error)})
    failed = any(row["status"] == "error" for row in reports)
    print(json.dumps({"status": "error" if failed else "verified", "methods": reports}, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
