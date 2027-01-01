"""Command line entry point: python -m voltguard <command>."""
import argparse
import json

COMMANDS = {
    "prepare": "download, extract and convert the dataset subset",
    "train": "train, export and score the models",
    "calibrate": "report rule statistics on the training split",
    "evaluate": "run the full engine over validation and test vehicles",
    "benchmark": "measure latency and throughput",
    "report": "write docs/results/summary.md and the README results block",
    "all": "prepare, train, calibrate, evaluate, benchmark, report",
    "serve": "replay test vehicles and serve the dashboard",
}


def run(cmd: str) -> None:
    if cmd == "prepare":
        from .dataset import prepare
        prepare()
    elif cmd == "train":
        from .models import train
        print(json.dumps(train()["test"], indent=2))
    elif cmd in ("calibrate", "evaluate"):
        from . import evaluate
        print(json.dumps(getattr(evaluate, cmd)(), indent=2))
    elif cmd == "benchmark":
        from .benchmark import benchmark
        print(json.dumps(benchmark(), indent=2))
    elif cmd == "report":
        from .report import report
        report()
    elif cmd == "all":
        import subprocess
        import sys
        for c in ("prepare", "train", "calibrate", "evaluate", "benchmark", "report"):
            print(f"== {c}", flush=True)     # fresh process each, so benchmark memory is clean
            subprocess.run([sys.executable, "-m", "voltguard", c], check=True)
    elif cmd == "serve":
        import uvicorn

        from .api import create_app
        from .config import load
        cfg = load("server")
        uvicorn.run(create_app(), host=cfg["host"], port=cfg["port"], log_level="warning")


def main() -> None:
    p = argparse.ArgumentParser(prog="voltguard")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, text in COMMANDS.items():
        sub.add_parser(name, help=text)
    run(p.parse_args().cmd)


if __name__ == "__main__":
    main()
