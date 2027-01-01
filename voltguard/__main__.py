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
    "postgres": "start or stop the local PostgreSQL database in Docker",
    "prometheus": "start or stop the local Prometheus server in Docker",
    "publish": "send queued events from the outbox to the broker",
    "consume": "store events from the broker in PostgreSQL",
    "sequences": "check the PostgreSQL events for sequence gaps and out-of-order arrivals",
    "outage": "test a broker, consumer and database outage and record the result (needs Docker)",
    "broker-kill": "kill the broker repeatedly and check that no acknowledged event is lost (needs Docker)",
    "cpp-parity": "check that the C++ service gives the same scores and alerts as Python",
    "cpp-benchmark": "time the C++ and Python inference paths on the same windows",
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

        from .cpp_runtime import available as built
        from .stack import available
        steps = ["prepare", "checks", "train", "calibrate", "evaluate", "crossval", "benchmark"]
        if built():
            steps += ["cpp-parity", "cpp-benchmark"]
        else:
            print("== The C++ service is not built: its checks are skipped, their last recorded results are kept")
        if available():
            steps += ["outage", "broker-kill"]
        else:
            print("== Docker is not running: outage and broker-kill skipped, their last recorded results are kept")
        for c in (*steps, "sequences"):      # every step after benchmark also renders the docs
            print(f"== {c}", flush=True)     # fresh process each, so benchmark memory is clean
            subprocess.run([sys.executable, "-m", "voltguard", c], check=True)
    elif cmd == "serve":
        import uvicorn

        from .cpp_runtime import BUILD, available
        if args.runtime == "cpp" and not available():
            raise SystemExit(f"the C++ service is not built; run: {BUILD}")

        from .api import create_app
        from .config import load
        cfg = load("server")
        uvicorn.run(create_app(database=args.db, runtime=args.runtime), host=cfg["host"], port=args.port or cfg["port"], log_level="warning")
    elif cmd in ("broker", "postgres", "prometheus"):
        from .stack import main as stack
        stack(cmd, args.action)
    elif cmd == "publish":
        from .publisher import main as publish
        publish(args.db, args.port, args.metrics_port)
    elif cmd == "consume":
        from .consumer import main as consume
        consume(args.db, args.port, args.metrics_port)
    elif cmd in ("cpp-parity", "cpp-benchmark"):
        from .cpp_compare import main as compare
        compare(cmd)
    elif cmd == "sequences":
        from .cloud import report_sequences
        from .report import render
        print(json.dumps(r := report_sequences(), indent=2))
        render()
        if not r.get("ok", True):
            raise SystemExit("sequence gaps or out-of-order arrivals found")
    elif cmd in ("outage", "broker-kill"):
        from .outage import main as outage
        outage(cmd)


def main() -> None:
    p = argparse.ArgumentParser(prog="voltguard")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, text in COMMANDS.items():
        s = sub.add_parser(name, help=text)
        if name in ("broker", "postgres", "prometheus"):
            s.add_argument("action", choices=("up", "down"))
        if name in ("serve", "publish", "consume"):
            s.add_argument("--db", help="SQLite file, or PostgreSQL connection string for consume (default: from configs/)")
            s.add_argument("--port", type=int)
        if name == "serve":
            s.add_argument("--runtime", choices=("python", "cpp"), default="python", help="where the models run (default: python)")
        if name in ("publish", "consume"):
            s.add_argument("--metrics-port", type=int, help="port for /metrics (default: from configs/metrics.yaml)")
    args = p.parse_args()
    run(args.cmd, args)


if __name__ == "__main__":
    main()
