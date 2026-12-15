"""Bundle collision-only S10 assets from an official SDK checkout for headless tests."""
import argparse
import hashlib
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def remove_visuals(path):
    tree = ET.parse(path)
    for parent in tree.iter():
        for child in list(parent):
            if child.tag == "mesh" or child.get("class") == "visual" and child.tag == "geom":
                parent.remove(child)
    if tree.findall(".//geom[@type='mesh']"):
        raise ValueError("A non-visual mesh remains. Check the SDK revision.")
    if any(body.find("inertial") is None for body in tree.iter("body")):
        raise ValueError("Missing explicit inertia")
    return ET.tostring(tree.getroot())


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--sdk", type=Path, required=True)
    arg.add_argument("--config", type=Path, required=True)
    arg.add_argument("--out", type=Path, required=True)
    arg.add_argument("scripts", type=Path, nargs="+")
    a = arg.parse_args()
    src = tomllib.loads(a.config.read_text())["source"]
    package = a.sdk / src["package"]
    policy = package / src["policy"]
    if hashlib.sha256(policy.read_bytes()).hexdigest() != src["sha256"]:
        raise ValueError("Wrong policy hash")
    xml = remove_visuals(package / src["model"])
    with ZipFile(a.out, "x", ZIP_DEFLATED) as bundle:
        bundle.writestr(src["model"], xml)
        bundle.write(policy, src["policy"])
        bundle.write(a.sdk / "LICENSE", "LICENSE-sdk")
        for file in [a.config, *a.scripts]:
            bundle.write(file, file.name)
    print(a.out, hashlib.sha256(a.out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
