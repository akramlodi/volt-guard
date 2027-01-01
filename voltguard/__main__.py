"""Command line entry point: python -m voltguard <command>."""
import argparse
import json

COMMANDS = {
    "prepare": "download, extract and convert the dataset subset",
    "train": "train, export and score the models",
    "calibrate": "report rule statistics on the training split",
    "evaluate": "run the full engine over validation and test vehicles",
    "benchmark": "measure latency and throughput",
    "crossval": "cross-validate the full system over vehicle IDs",
    "checks": "rerun the vehicle-ID split check and the leakage probe",
    "report": "regenerate every result and the generated parts of the docs (all steps above)",
    "render": "only rewrite the docs from the existing result files",
    "serve": "replay test vehicles and serve the dashboard",
    "broker": "start or stop the local Mosquitto broker in Docker",
    "publish": "send queued events from the outbox to the broker",
    "consume": "store events from the broker in the cloud database",
    "outage": "run the broker outage test and write docs/results/mqtt_outage.json",
}


def run(cmd: str, args) -> None:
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
    elif cmd == "crossval":
        from .crossval import cross_validate
        cross_validate()
    elif cmd == "checks":
        from .crossval import checks
        print(json.dumps(checks(), indent=2))
    elif cmd == "render":
        from .report import render
        render()
    elif cmd == "report":
        import subprocess
        import sys
        for c in ("prepare", "checks", "train", "calibrate", "evaluate", "crossval", "benchmark", "render"):
            print(f"== {c}", flush=True)     # fresh process each, so benchmark memory is clean
            subprocess.run([sys.executable, "-m", "voltguard", c], check=True)
    elif cmd == "serve":
        import uvicorn

        from .api import create_app
        from .config import load
        cfg = load("server")
        uvicorn.run(create_app(database=args.db), host=cfg["host"], port=args.port or cfg["port"], log_level="warning")

    elif cmd == "broker":
        from .broker import main as broker
        broker(args.action)
    elif cmd == "publish":
        from .publisher import main as publish
        publish(args.db, args.port)
    elif cmd == "consume":
        from .consumer import main as consume
        consume(args.db, args.port)
    elif cmd == "outage":
        from .outage import main as outage
        outage()


def main() -> None:
    p = argparse.ArgumentParser(prog="voltguard")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, text in COMMANDS.items():
        s = sub.add_parser(name, help=text)
        if name == "broker":
            s.add_argument("action", choices=("up", "down"))
        if name in ("serve", "publish", "consume"):
            s.add_argument("--db", help="database file (default: from configs/)")
            s.add_argument("--port", type=int)
    args = p.parse_args()
    run(args.cmd, args)


if __name__ == "__main__":
    main()
