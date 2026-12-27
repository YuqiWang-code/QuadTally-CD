"""Sync code and experiment records between the workstation and RSML-3."""

import argparse
import json
import posixpath
import shlex
import stat
import sys
from pathlib import Path

import paramiko

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / ".vscode" / "sftp.json"
UPLOAD = ("models", "tools", "tests", "docs", "train_scripts", "README.md", "AGENTS.md",
          ".gitignore", ".gitattributes", "requirements.txt")
SKIP = {".git", ".tmp", ".vscode", "__pycache__", ".pytest_cache", ".ipynb_checkpoints"}
BINARY = {".pyc", ".pth", ".pt", ".ckpt", ".safetensors", ".npz", ".npy"}


def ignored(name):
    return name in SKIP or Path(name).suffix in BINARY or ".tfevents." in name


def upload(sftp, local, remote):
    if ignored(local.name):
        return 0
    if local.is_file():
        sftp.put(str(local), remote)
        return 1
    try:
        sftp.stat(remote)
    except FileNotFoundError:
        sftp.mkdir(remote)
    return sum(upload(sftp, child, posixpath.join(remote, child.name)) for child in local.iterdir())


def download(sftp, remote, local):
    local.mkdir(parents=True, exist_ok=True)
    count = 0
    for item in sftp.listdir_attr(remote):
        if ignored(item.filename):
            continue
        source, target = posixpath.join(remote, item.filename), local / item.filename
        if stat.S_ISDIR(item.st_mode):
            count += download(sftp, source, target)
        elif stat.S_ISREG(item.st_mode):
            sftp.get(source, str(target))
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "upload", "download", "exec"))
    parser.add_argument("args", nargs="*")
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding="utf-8-sig"))
    root = cfg["remotePath"].rstrip("/")
    with paramiko.SSHClient() as client:
        client.load_system_host_keys()
        client.connect(cfg["host"], port=cfg["port"], username=cfg["username"],
                       key_filename=str(Path(cfg["privateKeyPath"]).expanduser()), timeout=15)
        if args.action in ("check", "exec"):
            command = "hostname && pwd && ls -ld outputs" if args.action == "check" else " ".join(args.args)
            if not command:
                parser.error("exec requires a command")
            with client.get_transport().open_session() as channel:
                channel.set_combine_stderr(True)
                channel.exec_command(f"cd {shlex.quote(root)} && {command}")
                for line in channel.makefile("rb"):
                    sys.stdout.buffer.write(line)
                    sys.stdout.buffer.flush()
                return channel.recv_exit_status()
        with client.open_sftp() as sftp:
            if args.action == "download":
                count = download(sftp, root + "/outputs", ROOT / "outputs")
            else:
                targets = args.args or UPLOAD
                count = 0
                for item in targets:
                    local = (ROOT / item).resolve()
                    rel = local.relative_to(ROOT)
                    if rel.parts[0] not in UPLOAD or any(ignored(p) for p in rel.parts):
                        parser.error(f"Not a project source path: {item}")
                    count += upload(sftp, local, posixpath.join(root, rel.as_posix()))
            print(f"{args.action}: {count} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
