"""Compare completed inference acceptances with fixed device and relocation tolerances."""
import argparse
import json
from pathlib import Path

import numpy as np

KEYS = ("raw_model", "normalized_model", "raw_native", "normalized_native")


def arrays(directory, case):
    body = json.loads((directory / f"{case}-response.json").read_text())
    assert body["status"] == "success"
    result = []
    for row in body["result"]["maps"]:
        path = directory.joinpath("tool-outputs", *row["scores_asset"].split("/")[1:])
        with np.load(path, allow_pickle=False) as values:
            result.append({key: values[key].copy() for key in KEYS})
    return result


def differences(left, right):
    assert len(left) == len(right)
    errors = {key: 0.0 for key in KEYS}
    for a, b in zip(left, right):
        for key in KEYS:
            assert a[key].shape == b[key].shape and a[key].dtype == b[key].dtype == np.float32
            assert np.isfinite(a[key]).all() and np.isfinite(b[key]).all()
            errors[key] = max(errors[key], float(np.max(np.abs(a[key].astype(np.float64) - b[key].astype(np.float64)))))
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-run", type=Path, required=True)
    parser.add_argument("--gpu-run", type=Path, required=True)
    parser.add_argument("--relocation-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for directory in (args.cpu_run, args.gpu_run, args.relocation_run):
        assert json.loads((directory / "acceptance.json").read_text())["status"] == "passed"
    cases = {}
    for case in ("full-five", "single", "subset", "reverse", "boundaries"):
        error = differences(arrays(args.cpu_run, case), arrays(args.gpu_run, case))
        assert max(error["normalized_model"], error["normalized_native"]) <= 1e-4, (case, error)
        cases[case] = error
    relocated = {}
    report = json.loads((args.relocation_run / "acceptance.json").read_text())
    for entry in report["devices"]:
        device = entry["device"]
        actual = []
        for index in range(5):
            with np.load(args.relocation_run / device.replace(":", "-") / f"image-{index}.npz", allow_pickle=False) as values:
                actual.append({key: values[key].copy() for key in KEYS})
        expected = arrays(args.cpu_run if device == "cpu" else args.gpu_run, "full-five")
        error = differences(actual, expected)
        assert max(error.values()) == 0, (device, error)
        relocated[device] = error
    output = {"status": "passed", "cpu_gpu_normalized_tolerance": 1e-4, "cases_max_abs_error": cases,
              "relocation_same_device_tolerance": 0, "relocation_max_abs_error": relocated,
              "max_normalized_error": max(value[key] for value in cases.values() for key in ("normalized_model", "normalized_native"))}
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output))


if __name__ == "__main__":
    main()
