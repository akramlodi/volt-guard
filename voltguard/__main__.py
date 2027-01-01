"""Command line entry point: python -m voltguard <command>."""
import argparse
import json


def main() -> None:
    p = argparse.ArgumentParser(prog="voltguard")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare", help="download, extract and convert the dataset subset")
    sub.add_parser("train", help="train, export and score the models")
    sub.add_parser("calibrate", help="report rule statistics on the training split")
    sub.add_parser("evaluate", help="run the full engine over validation and test vehicles")
    a = p.parse_args()
    if a.cmd == "prepare":
        from .dataset import prepare
        prepare()
    elif a.cmd == "train":
        from .models import train
        train()
    elif a.cmd == "calibrate":
        from .evaluate import calibrate
        print(json.dumps(calibrate(), indent=2))
    elif a.cmd == "evaluate":
        from .evaluate import evaluate
        print(json.dumps(evaluate(), indent=2))


if __name__ == "__main__":
    main()
