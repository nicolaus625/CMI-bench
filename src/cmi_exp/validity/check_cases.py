"""Run a format-view implementation on the frozen cases (cases.jsonl) and report every row whose primary class or flag set
differs from the expected one. Exit 0 only when all checked rows agree.

    python -m cmi_exp.validity.check_cases cmi_exp.validity.claude_impl [--cases PATH] [--show N]

The implementation module must define classify(task, records) -> one dict per record with "primary" and "flags".
"""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("impl", help="module path, e.g. cmi_exp.validity.claude_impl")
    ap.add_argument("--cases", default=str(Path(__file__).with_name("cases.jsonl")))
    ap.add_argument("--show", type=int, default=1000, help="print at most this many failures")
    args = ap.parse_args(argv)
    impl = importlib.import_module(args.impl)
    cases = [json.loads(line) for line in open(args.cases, encoding="utf-8") if line.strip()]
    checked = failed = crashed = 0
    for case in cases:
        records = copy.deepcopy(case["records"])          # an implementation must not depend on, or change, its input
        try:
            out = impl.classify(case["task"], records)
        except Exception as exc:                          # noqa: BLE001 - reported per case
            crashed += 1
            failed += len(case["expect"])
            checked += len(case["expect"])
            print(f"CRASH {case['id']} ({case['task']}): {type(exc).__name__}: {exc}")
            continue
        if len(out) != len(records):
            print(f"FAIL {case['id']}: {len(out)} results for {len(records)} records")
        for e in case["expect"]:
            checked += 1
            got = out[e["row"]] if e["row"] < len(out) else {}
            gp, gf = got.get("primary"), sorted(got.get("flags", []))
            if gp != e["primary"] or gf != sorted(e["flags"]):
                failed += 1
                if failed <= args.show:
                    resp = case["records"][e["row"]].get("response")
                    print(f"FAIL {case['id']} row {e['row']} [{case['rule']}] response={resp!r:.120}\n"
                          f"     expected {e['primary']} {sorted(e['flags'])}\n     got      {gp} {gf}")
    print(f"{len(cases)} cases, {checked} checked rows, {failed} failed, {crashed} cases crashed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
