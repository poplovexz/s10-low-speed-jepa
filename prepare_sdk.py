"""Export the two complete ROS packages from an immutable upstream Git tree."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory, TemporaryFile
import tomllib


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(args, scratch):
    conf = tomllib.loads(args.config.read_text())["source"]
    sdk = tomllib.loads(args.spec.read_text())["source"]
    revision = conf["sdk_version"]
    paths = [conf["package"], *sdk["dependencies"]]
    repo = args.checkout or scratch / "upstream"

    def git(*parts, **kw):
        return subprocess.run(["git", "-C", str(repo), *parts], check=True, **kw)

    if args.checkout is None:
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout",
                        sdk["url"], str(repo)], check=True)
        git("sparse-checkout", "set", *paths)
        git("checkout", "--detach", revision)
    actual = git("rev-parse", "--verify", revision + "^{commit}",
                 capture_output=True, text=True).stdout.strip()
    if actual != revision:
        raise ValueError("The SDK reference must be a full commit hash")
    work = scratch / "ws"
    with TemporaryFile() as buf:
        git("archive", "--format=tar", revision, "--", *paths, *sdk["notices"], stdout=buf)
        buf.seek(0)
        with tarfile.open(fileobj=buf) as archive:
            archive.extractall(work, filter="data")
    for package in paths:
        if not (work / package / "package.xml").is_file():
            raise ValueError(f"Incomplete package: {package}")

    model = work / conf["package"] / conf["policy"]
    if sha(model) != conf["sha256"]:
        raise ValueError("Upstream model mismatch")
    if args.policy:
        expected = json.loads(args.reference.read_text())["policy"]
        if sha(args.policy) != expected:
            raise ValueError("The policy does not match the recorded simulation")
        shutil.copyfile(args.policy, model)
        if sha(model) != expected:
            raise ValueError("Policy installation failed")
    work.rename(args.out)
    print("SDK", actual)
    print("ONNX", sha(args.out / model.relative_to(work)))
    print("workspace", args.out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "spec", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--checkout", type=Path, help="local Git mirror containing the SDK revision")
    cli.add_argument("--policy", type=Path, help="omit to export the factory workspace")
    cli.add_argument("--reference", type=Path, help="parity JSON for the candidate")
    a = cli.parse_args()
    if a.policy and not a.reference:
        cli.error("Candidate requires --reference")
    if a.out.exists():
        raise FileExistsError(a.out)
    with TemporaryDirectory(dir=a.out.parent) as temp:
        prepare(a, Path(temp))
