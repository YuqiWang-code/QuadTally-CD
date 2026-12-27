"""Archive model sources, Run plans and experiment summaries at a release."""

import argparse
import io
import json
import subprocess
import tarfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(["git", "-c", f"safe.directory={ROOT.as_posix()}", "-C", str(ROOT), *args])


def sources(revision, *paths):
    data = git("archive", "--format=tar", revision, "--", *paths)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        return {item.name: archive.extractfile(item).read().decode("utf-8") for item in archive
                if item.isfile() and item.name.endswith((".py", ".json", ".sh", ".txt"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="Release name, for example v1.0")
    parser.add_argument("--run", required=True, help="Run0, Run1, Run2, ...")
    parser.add_argument("--revision", default="HEAD", help="Git revision used for training")
    args = parser.parse_args()
    rev = git("rev-parse", args.revision + "^{commit}").decode().strip()
    branch = "v0_baseline" if args.run == "Run0" else "v1_quadtally"
    folder = "docs/experiments/" + ("" if args.run == "Run0" else branch + "/")
    planfile = folder + args.run + "_plan.json"
    files = sources(rev, "models", "tools", "requirements.txt", planfile,
                    "train_scripts/common.sh", f"train_scripts/{branch}/{args.run}")
    plan = json.loads(files[planfile])
    records = git("rev-parse", "HEAD").decode().strip()
    summaries = {}
    paths = git("ls-tree", "-r", "--name-only", records, "outputs/" + branch).decode().splitlines()
    for path in paths:
        if path.startswith(f"outputs/{branch}/{args.run}_") and path.endswith("/summary.json"):
            raw = git("show", f"{records}:{path}").decode()
            row = json.loads(raw)
            if row["step"] == plan["steps"] and row.get("code_commit", rev) == rev:
                summaries[path] = raw
    archive = ROOT / "docs/已归档的想法和快照" / branch
    archive.mkdir(parents=True, exist_ok=True)
    output = archive / f"{args.version}_models_metrics_snapshot_{date.today():%Y%m%d}.txt"
    with output.open("x", encoding="utf-8") as stream:
        stream.write(f"{args.version} · {branch}/{args.run}\n训练版本 {rev}\n已归档结果版本 {records}\n")
        stream.write(f"完成组摘要 {len(summaries)}\n")
        for name, body in {planfile: files.pop(planfile), **summaries, **files}.items():
            stream.write(f"\n=== {name} ===\n{body.rstrip()}\n")
    print(output)


if __name__ == "__main__":
    main()
