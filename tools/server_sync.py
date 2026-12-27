"""Sync code and experiment records between the workstation and RSML-3."""

import argparse
import json
import posixpath
import shlex
import stat
import subprocess
import sys
from pathlib import Path

import paramiko

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / ".vscode" / "sftp.json"
UPLOAD = ("models", "tools", "tests", "docs", "train_scripts", "README.md", "AGENTS.md",
          ".gitignore", ".gitattributes", "requirements.txt", ".vscode/sftp.example.json")
SKIP = {".git", ".tmp", ".vscode", "__pycache__", ".pytest_cache", ".ipynb_checkpoints", "queue.lock"}
BINARY = {".pyc", ".pth", ".pt", ".ckpt", ".safetensors", ".npz", ".npy", ".tmp", ".pid"}


def ignored(name):
    return name in SKIP or Path(name).suffix in BINARY or ".tfevents." in name


def release_archive():
    git = ["git", "-c", f"safe.directory={ROOT.as_posix()}", "-C", str(ROOT)]
    if subprocess.check_output([*git, "status", "--porcelain", "--", *UPLOAD]):
        raise ValueError("Commit project changes before publishing a release")
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    return head, subprocess.check_output([*git, "archive", "--format=tar", head, "--", *UPLOAD])


def publish(client, root):
    """Install a Git revision without rewriting any running job's working tree."""
    head, archive = release_archive()
    target = f"releases/{head[:12]}"
    script = f"""set -eu
cd {shlex.quote(root)}
mkdir -p releases
if [ -f {target}/.commit ]; then
    test "$(cat {target}/.commit)" = {head}
    cat >/dev/null
else
    stage=$(mktemp -d releases/.upload.XXXXXX)
    tar -xf - -C "$stage"
    ln -s ../../outputs "$stage/outputs"
    test -d "$stage/outputs"
    echo {head} > "$stage/.commit"
    mv -T "$stage" {target}
fi
ln -s {target} .current-$$
mv -Tf .current-$$ current
cd -P current
pwd
cat .commit
"""
    with client.get_transport().open_session() as channel:
        channel.set_combine_stderr(True)
        channel.exec_command(script)
        channel.sendall(archive)
        channel.shutdown_write()
        print(channel.makefile("rb").read().decode(), end="")
        return channel.recv_exit_status()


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
    if args.action != "exec" and args.args:
        parser.error("Only exec accepts arguments. Upload publishes one complete Git revision.")
    cfg = json.loads(CONFIG.read_text(encoding="utf-8-sig"))
    root = cfg["remotePath"].rstrip("/")
    with paramiko.SSHClient() as client:
        client.load_system_host_keys()
        client.connect(cfg["host"], port=cfg["port"], username=cfg["username"],
                       key_filename=str(Path(cfg["privateKeyPath"]).expanduser()), timeout=15)
        if args.action == "upload":
            return publish(client, root)
        if args.action in ("check", "exec"):
            command = ("hostname && pwd -P && readlink -f outputs && "
                       "if [ -f .commit ]; then cat .commit; else echo 'No published revision'; fi"
                       if args.action == "check" else " ".join(args.args))
            if not command:
                parser.error("exec requires a command")
            with client.get_transport().open_session() as channel:
                channel.set_combine_stderr(True)
                channel.exec_command(f"cd {shlex.quote(root)} || exit 1\n"
                                     f"if [ -L current ]; then cd -P current || exit 1; fi\n{command}")
                for line in channel.makefile("rb"):
                    sys.stdout.buffer.write(line)
                    sys.stdout.buffer.flush()
                return channel.recv_exit_status()
        with client.open_sftp() as sftp:
            count = download(sftp, root + "/outputs", ROOT / "outputs")
            print(f"{args.action}: {count} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
