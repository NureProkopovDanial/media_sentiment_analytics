#!/usr/bin/env python3
"""ONE command for the author's computer: install dependencies, run the tests (including a real-Streamlit check),
collect the Steam corpus, run E1-E3 and write docs/RESULTS.md. Everything is logged to run_all.log.

    python scripts/run_all.py                 # full run (~15-30 min, mostly model training)
    python scripts/run_all.py --quick         # E1 with one seed
    python scripts/run_all.py --no-install    # skip pip install
"""
from __future__ import annotations

import argparse
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "run_all.log"


def run(title: str, cmd: list[str], log) -> int:
    line = f"\n===== {title}: {' '.join(cmd)}"
    print(line, flush=True)
    log.write(line + "\n")
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace")
    for out in p.stdout:
        print(out, end="", flush=True)
        log.write(out)
    rc = p.wait()
    msg = f"===== {title}: {'OK' if rc == 0 else f'FAILED (exit {rc})'} in {time.perf_counter() - t0:.0f} s"
    print(msg, flush=True)
    log.write(msg + "\n")
    log.flush()
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-install", action="store_true")
    a = ap.parse_args(argv)
    py = sys.executable
    status = {}
    with LOG.open("w", encoding="utf-8") as log:
        log.write(f"python {platform.python_version()} on {platform.platform()}\n")
        if sys.version_info < (3, 10):
            print("Python 3.10 or newer is required.")
            return 2
        if not a.no_install:
            status["install"] = run("Install dependencies", [py, "-m", "pip", "install", "-r", "requirements-dev.txt"], log)
        status["tests"] = run("Automated tests", [py, "-m", "pytest", "-q", "-p", "no:cacheprovider"], log)
        status["collect"] = run("Collect Steam corpus", [py, "scripts/collect_steam_corpus.py"], log)
        corpus_ok = (ROOT / "data" / "steam_corpus" / "corpus.csv.gz").exists()
        exp = [py, "scripts/run_experiments.py"] + (["--quick"] if a.quick else []) + ([] if corpus_ok else ["--only", "e2"])
        status["experiments"] = run("Experiments E1-E3", exp, log)
        status["report"] = run("Write docs/RESULTS.md", [py, "scripts/make_report.py"], log)
        summary = "\n".join(f"  {k:12s} {'OK' if v == 0 else 'FAILED'}" for k, v in status.items())
        log.write("\nSUMMARY\n" + summary + "\n")
    print("\n================ SUMMARY ================\n" + summary)
    print(f"\nFull log: {LOG}\nResults:  {ROOT / 'results'}\nReport:   {ROOT / 'docs' / 'RESULTS.md'}")
    if any(status.values()):
        print("\nSomething failed. Send run_all.log to Claude (or just tell Claude it is done: it can read the folder).")
    return 0 if not any(status.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
