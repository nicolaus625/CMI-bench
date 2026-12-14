"""exp-002 checks (run from the repository root):

1. the frozen cases: build cases.jsonl, run claude_impl on it (cmi_exp.validity.check_cases);
2. the scorer view against evaluate.py on the old outputs of all 11 models:
   - get_pred and get_beat: the nested originals are taken out of evaluate.py's source and run on every response;
   - the Guzheng regexes appear verbatim in convert_to_frame_labels;
   - per task, the mean of the scorer view's row scores equals evaluate.py's own number: exclusive_multiclass_acc (closed and
     pitch), key_ensamble_score, melody_evaluation, batch_wer_cer (WER);
3. claude_impl runs on every old file without an error, every row gets one of the primary classes.

    python -I tests/validity_selftest.py [--models qwen2,ltu_as] [--new-results]

--new-results adds every model folder under model/new_results (Weixiong's outputs under the current instructions) to the
checks of 2 and 3, named new/<model>.
"""
from __future__ import annotations

import argparse
import inspect
import io
import os
import re
import subprocess
import sys
import textwrap
import time
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)] + [p for p in os.environ.get("EXTRA_PYTHONPATH", "").split(":") if p]   # python -I ignores PYTHONPATH

OLD = {m: ROOT / "model/results" / m for m in ("flamingo", "gama", "gama_it", "ltu", "mullama", "musilingo", "qwen", "qwen2",
                                               "salmonn")}
OLD.update({m: ROOT / "eval/output" / m for m in ("ltu_as", "pengi")})
PRIMARY = {"EMPTY", "REFUSAL", "NO_ANSWER", "MULTI_ANSWER", "VALID_CORRECT", "VALID_WRONG", "VALID"}
FAILS = []


def fail(msg):
    FAILS.append(msg)
    print("FAIL", msg, flush=True)


def nested(func, name, stop, env):
    """The nested function `name` defined in func's source (up to the line starting with `stop`), executed in env."""
    lines = inspect.getsource(func).splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip().startswith(f"def {name}("))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].strip().startswith(stop))
    ns = dict(env)
    exec(textwrap.dedent("\n".join(lines[start:end])), ns)
    return ns[name]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="", help="comma-separated; default: the 11 old models, and with --new-results every "
                    "new/<model> too")
    ap.add_argument("--new-results", action="store_true", help="add every model folder under model/new_results as new/<model>")
    args = ap.parse_args()
    if args.new_results:
        for d in sorted(p for p in (ROOT / "model/new_results").iterdir() if p.is_dir()):
            OLD[f"new/{d.name}"] = d
    models = [m for m in args.models.split(",") if m] or list(OLD)

    # 1. cases
    r = subprocess.run([sys.executable, "-m", "cmi_exp.validity.build_cases"], cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}:{os.environ.get('PYTHONPATH', '')}"})
    print(r.stdout.strip(), r.stderr.strip()[-2000:])
    if r.returncode:
        fail("build_cases")
    r = subprocess.run([sys.executable, "-m", "cmi_exp.validity.check_cases", "cmi_exp.validity.claude_impl"], cwd=ROOT,
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}:{os.environ.get('PYTHONPATH', '')}"})
    print(r.stdout[-20000:], r.stderr[-3000:])
    if r.returncode:
        fail("check_cases claude_impl")

    # 2. scorer view against evaluate.py
    import numpy as np
    from cmi_exp.validity import claude_impl, scorer_parse as sp
    ev = sp.ev
    orig_get_pred = nested(ev.key_ensamble_score, "get_pred", "score_list = []", {"re": re})
    orig_get_beat = nested(ev.beat_tracking, "get_beat", "results = []", {"re": re, "np": np})
    src = inspect.getsource(ev.convert_to_frame_labels)
    for name in ("GUZHENG_TUPLE", "GUZHENG_DICT"):
        if getattr(sp, name) not in src:
            fail(f"{name} is not verbatim in convert_to_frame_labels")
    totals = {}
    t0 = time.time()
    for m in models:
        for path in sorted(OLD[m].glob("*.jsonl")):
            task = sp.task_of(path)
            raw = sp.load_records(path)
            data = ev.load_result_file(str(path))
            view = sp.scorer_view(task, raw)
            scores = [v["score"] for v in view]
            label = f"{m}/{path.name}"
            if task == "GS_key":
                for rec, v in zip(data, view):
                    try:
                        o = orig_get_pred(rec["response"])
                    except Exception:
                        o = None
                    if o != v["scorer_answer"]:
                        fail(f"{label}: get_pred {rec['response']!r:.80} -> {o} vs {v['scorer_answer']}")
                        break
                ref = ev.key_ensamble_score(data)
                if not np.isclose(ref, np.mean(scores), rtol=0, atol=1e-12):
                    fail(f"{label}: key score {ref} vs {np.mean(scores)}")
            elif task in sp.BEAT:
                for rec, v in zip(data, view):
                    o = [float(t) for t in orig_get_beat(rec["response"])]
                    if o != v["scorer_answer"]:
                        fail(f"{label}: get_beat {rec['response']!r:.80}")
                        break
                ref = []
                for rec in data:
                    try:
                        ref.append(ev.mir_eval.beat.f_measure(orig_get_beat(rec["correct_answer"]), orig_get_beat(rec["response"])))
                    except Exception:
                        ref.append(0)
                if not np.isclose(np.mean(ref), np.mean(scores), rtol=0, atol=1e-12):
                    fail(f"{label}: beat F {np.mean(ref)} vs {np.mean(scores)}")
            elif task in sp.CLOSED or task == "Nsynth_pitch":
                ref = ev.exclusive_multiclass_acc(data)
                if not np.isclose(ref, np.mean(scores), rtol=0, atol=1e-12):
                    fail(f"{label}: accuracy {ref} vs {np.mean(scores)}")
            elif task == "MedleyDB":
                with redirect_stdout(io.StringIO()):
                    ref = ev.melody_evaluation(data)
                if not np.isclose(ref, np.mean(scores), rtol=0, atol=1e-12):
                    fail(f"{label}: melody {ref} vs {np.mean(scores)}")
            elif task == "DSing":
                try:
                    ref = ev.batch_wer_cer(data)[0]
                except Exception as exc:
                    ref = None
                    print(f"note {label}: batch_wer_cer raised {type(exc).__name__}: {exc}")
                if ref is not None and (None in scores or not np.isclose(ref, np.mean(scores), rtol=0, atol=1e-12)):
                    fail(f"{label}: WER {ref} vs {scores[:3]}")
            # 3. the format view runs
            out = claude_impl.classify(task, raw)
            if len(out) != len(raw) or any(o["primary"] not in PRIMARY for o in out):
                fail(f"{label}: classify gave {len(out)} rows / bad classes")
            for o in out:
                totals.setdefault(task, {}).setdefault(o["primary"], 0)
                totals[task][o["primary"]] += 1
        print(f"{m} done, {time.time() - t0:.0f}s", flush=True)
    for task in sorted(totals):
        print(task, dict(sorted(totals[task].items())))
    print(f"{len(FAILS)} failures")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
