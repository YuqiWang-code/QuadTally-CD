"""Archive model sources, Run plans and experiment summaries at a release."""

import argparse
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="Release name, for example v1.0")
    args = parser.parse_args()
    branch = "v0_baseline" if args.version.startswith("v0") else "v1_quadtally"
    archive = ROOT / "docs/已归档的想法和快照" / branch
    archive.mkdir(parents=True, exist_ok=True)
    output = archive / f"{args.version}_models_metrics_snapshot_{date.today():%Y%m%d}.txt"
    experiments = ROOT / "docs/experiments"
    plans = [experiments / "Run0_plan.json"] if branch == "v0_baseline" else (experiments / branch).glob("*_plan.json")
    summaries = (ROOT / "outputs" / branch).glob("*/*/summary.json")
    with output.open("x", encoding="utf-8") as stream:
        for path in sorted([*(ROOT / "models").rglob("*.py"), *plans, *summaries]):
            stream.write(f"\n=== {path.relative_to(ROOT).as_posix()} ===\n")
            stream.write(path.read_text(encoding="utf-8"))
    print(output)


if __name__ == "__main__":
    main()
