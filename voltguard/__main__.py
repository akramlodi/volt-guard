"""Command line entry point: python -m voltguard <command>."""
import argparse


def main() -> None:
    p = argparse.ArgumentParser(prog="voltguard")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare", help="download, extract and convert the dataset subset")
    sub.add_parser("train", help="train, export and score the models")
    a = p.parse_args()
    if a.cmd == "prepare":
        from .dataset import prepare
        prepare()
    elif a.cmd == "train":
        from .models import train
        train()


if __name__ == "__main__":
    main()
