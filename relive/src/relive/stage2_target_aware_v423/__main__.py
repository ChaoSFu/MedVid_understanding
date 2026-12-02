"""Audit a sealed V4.2.2 run with deterministic response-envelope normalization."""

import argparse
import json

from .audit import audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run-dir", required=True)
    parser.add_argument("--cohort-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    try:
        report = audit(**vars(parser.parse_args(argv)))
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
