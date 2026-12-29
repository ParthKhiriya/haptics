"""Round 2 with one command. Safe to stop and start again: finished folds and finished steps are not repeated.

    uv run --with vibromaf==0.0.8 python scripts/v2/run_all.py --smoke     # first: every step on a few materials
    uv run --with vibromaf==0.0.8 python scripts/v2/run_all.py             # then: the real run

    --list             show the steps and their state
    --only A B         run only these steps          --redo A B   run these again although they are finished
    --skip-steel       leave the steel tooltip out   --no-tap     leave the tap-sound candidates out
    --skip-b5          leave B5 out (the longest step); its rows are then missing in the metric table

If a step fails, the steps that need it are skipped, all others still run. Logs: cache/logs/v2/<step>.log.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from haptics.config import REPO_ROOT, git_hash
from haptics.v2.common import open_run, parser

HERE = Path(__file__).resolve().parent
# name, script + arguments, needed steps, rough time on an RTX 4050 (hours; from the committed runs where known)
STEPS = [
    ("preflight", ["preflight.py"], [], 0.02),
    ("seen_vs_unseen", ["seen_vs_unseen.py"], ["preflight"], 0.05),
    ("save_baselines", ["save_outputs.py", "--group", "baselines"], ["preflight"], 0.1),
    ("save_audio", ["save_outputs.py", "--group", "audio"], ["preflight"], 0.3),
    ("save_image", ["save_outputs.py", "--group", "image"], ["preflight"], 0.5),
    ("tap", ["prepare_tap.py"], ["preflight"], 0.1),
    ("error_analysis", ["error_analysis.py"], ["preflight"], 0.05),
    ("improve_select", ["improve.py", "select"], ["preflight", "tap"], 1.3),
    ("improve_final", ["improve.py", "final"], ["improve_select"], 0.8),
    ("save_zhan", ["save_outputs.py", "--group", "zhan"], ["preflight"], 2.3),
    ("save_cai", ["save_outputs.py", "--group", "cai"], ["preflight"], 5.3),
    ("prior_metrics", ["prior_metrics.py"], ["save_baselines", "save_audio", "save_image", "save_zhan", "save_cai"], 0.4),
    ("learning_curve", ["learning_curve.py"], ["preflight"], 2.0),
    ("steel_prepare", ["run_steel.py", "prepare"], ["preflight"], 0.1),
    ("steel_models", ["run_steel.py", "models"], ["steel_prepare"], 1.0),
    ("steel_zhan", ["run_steel.py", "zhan"], ["steel_prepare"], 2.5),
    ("steel_report", ["run_steel.py", "report"], ["steel_models", "steel_zhan"], 0.4),
    ("leaky_split", ["leaky_split.py"], ["preflight"], 0.7),
]
REPEAT = {"preflight"}                                   # always run again


def code_version() -> str:
    """Fingerprint of the round-2 code: after a code fix (git pull) finished steps are run again, which is quick,
    because their finished folds are still reused."""
    h = hashlib.sha1()
    for f in sorted([*HERE.glob("*.py"), *(REPO_ROOT / "src" / "haptics" / "v2").glob("*.py")]):
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def execute(cmd: list[str], log: Path) -> int:
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"}
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  {' '.join(cmd)}\n")
        p = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        try:
            for line in p.stdout:
                print("    " + line, end="", flush=True)
                f.write(line)
                f.flush()
            return p.wait()
        except KeyboardInterrupt:
            p.terminate()
            p.wait()
            raise


def main(argv=None) -> int:
    ap = parser(__doc__)
    names = [s[0] for s in STEPS]
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", nargs="+", choices=names, metavar="STEP")
    ap.add_argument("--redo", nargs="+", choices=names, metavar="STEP", default=[])
    ap.add_argument("--skip-steel", action="store_true")
    ap.add_argument("--skip-b5", action="store_true")
    ap.add_argument("--no-tap", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--accept-differences", action="store_true", help="go on although a re-run differs from the committed scores")
    args = ap.parse_args(argv)
    run = open_run(args)
    base = run.cfg.cache_dir / "smoke" if args.smoke else run.cfg.cache_dir
    logs, state_file = base / "logs" / "v2", base / "logs" / "v2" / "state.json"
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}
    version = code_version()
    dropped = {n for n in names if (args.skip_steel and n.startswith("steel")) or (args.skip_b5 and n == "save_cai") or (args.no_tap and n == "tap")}
    done = lambda n: state.get(n, {}).get("ok") and state[n].get("code") == version and state[n].get("extra") == extra(n)

    def extra(n) -> list[str]:
        e = []
        if n == "improve_select" and args.no_tap:
            e.append("--no-tap")
        if n == "prior_metrics" and args.skip_b5:
            e.append("--allow-missing")
        if n.startswith("save_") and args.accept_differences:
            e.append("--accept-differences")
        if n == "preflight" and args.allow_cpu:
            e.append("--allow-cpu")
        return e

    todo = [s for s in STEPS if s[0] not in dropped and (not args.only or s[0] in args.only)]
    if args.list:
        for n, _, need, h in STEPS:
            print(f"  {'left out' if n in dropped else 'done' if done(n) else 'to do':9s} {n:16s} about {h:4.2f} h   needs: {', '.join(need) or '-'}")
        return 0
    failed, results = set(), []
    for n, cmd, need, hours in todo:
        blocked = [x for x in need if x in failed]
        if blocked:
            failed.add(n)
            results.append((n, f"skipped, needs {', '.join(blocked)}"))
            continue
        if done(n) and n not in args.redo and n not in REPEAT:
            results.append((n, "already done"))
            continue
        print(f"\n=== {n} ({'smoke' if args.smoke else f'about {hours:.2f} h'}) ===", flush=True)
        t = time.time()
        full = [sys.executable, str(HERE / cmd[0]), *cmd[1:], *(["--config", args.config] if args.config else []), *(["--smoke"] if args.smoke else []), *extra(n)]
        code = execute(full, logs / f"{n}.log")
        minutes = (time.time() - t) / 60
        state[n] = dict(ok=code == 0, exit_code=code, minutes=round(minutes, 1), finished=time.strftime("%Y-%m-%d %H:%M:%S"), git=git_hash(),
                        code=version, extra=extra(n))
        state_file.write_text(json.dumps(state, indent=1), encoding="utf-8")
        results.append((n, f"done in {minutes:.1f} min" if code == 0 else f"FAILED (exit code {code}), see {logs / (n + '.log')}"))
        if code != 0:
            failed.add(n)
            if n == "preflight":
                break
    print("\n=== summary ===")
    for n, r in results:
        print(f"  {n:16s} {r}")
    print(f"\nresults: {run.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
