"""Command line interface.

    python -m student_ml train [--fast]
    python -m student_ml report
    python -m student_ml predict students.csv --scenario after_g1 -o scored.csv
"""
import argparse
import sys

import pandas as pd

from .config import DEFAULT_SCENARIO, SCENARIOS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="student_ml", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="tune, compare and save models for all scenarios")
    train.add_argument("--fast", action="store_true", help="few search iterations (for CI / quick checks)")
    train.add_argument("--scenario", choices=list(SCENARIOS), action="append",
                       help="train only this scenario (can be repeated)")

    sub.add_parser("report", help="build figures and analysis from the saved models")

    predict = sub.add_parser("predict", help="score a CSV of students")
    predict.add_argument("csv")
    predict.add_argument("--scenario", choices=list(SCENARIOS), default=DEFAULT_SCENARIO)
    predict.add_argument("-o", "--output", help="write results here instead of printing")

    args = parser.parse_args(argv)

    if args.command == "train":
        from . import train as training

        training.run(n_iter=3 if args.fast else 30, repeats=1 if args.fast else 3, scenarios=args.scenario)
    elif args.command == "report":
        from . import report

        report.run()
        print("Figures written to reports/figures/")
    else:
        from .predict import predict_frame

        students = pd.read_csv(args.csv, sep=None, engine="python")
        result = pd.concat([students, predict_frame(students, args.scenario)], axis=1)
        if args.output:
            result.to_csv(args.output, index=False)
            print(f"Scored {len(result)} students -> {args.output}")
        else:
            print(result[["risk_probability", "at_risk", "risk_level"]].to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
