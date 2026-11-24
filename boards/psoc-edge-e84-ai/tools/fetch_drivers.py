#!/usr/bin/env python3
"""Fetches the parts of Infineon's software for the PSOC Edge E84 AI Kit that are not in this
repository: emUSB-Host, mtb-srf and wifi-resources. They are under Infineon's end user licence
agreement, not under an open-source licence, so the repository does not redistribute them
(README.md of the board, "Third-party code").

    python3 boards/psoc-edge-e84-ai/tools/fetch_drivers.py           # fetch what is missing
    python3 boards/psoc-edge-e84-ai/tools/fetch_drivers.py --check   # only say what is missing

Each library comes from its repository at github.com/Infineon, at the release this board was
written for. Only the files named in drivers/fetched.sha256 are taken, and each one is checked
against its SHA-256 sum there. Needs git 2.25 or newer and access to github.com. Whoever runs
this accepts Infineon's licence of the files (drivers/<library>/LICENSE*).
"""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

DRIVERS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "drivers")
MANIFEST = os.path.join(DRIVERS, "fetched.sha256")

#: Library (its directory under drivers/) -> repository and release tag.
SOURCES = {
    "emusb-host": ("https://github.com/Infineon/emusb-host.git", "release-v2.3.1"),
    "mtb-srf": ("https://github.com/Infineon/mtb-srf.git", "release-v1.2.1"),
    "wifi-resources": ("https://github.com/Infineon/wifi-resources.git", "release-v3.0.6"),
}


def read_manifest():
    """Library -> [(SHA-256, path inside the library)], from the lines '<sum>  <library>/<path>'."""
    files = {}
    with open(MANIFEST, encoding="utf-8") as manifest:
        for line in manifest:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            digest, path = line.split("  ", 1)
            library, inside = path.split("/", 1)
            if library not in SOURCES:
                sys.exit(f"{MANIFEST}: no source is known for '{library}'")
            files.setdefault(library, []).append((digest, inside))
    return files


def sha256(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def state(library, files):
    """What of a library is not as the manifest says: [(path, 'missing' or 'differs')]."""
    wrong = []
    for digest, inside in files:
        path = os.path.join(DRIVERS, library, inside)
        if not os.path.isfile(path):
            wrong.append((inside, "missing"))
        elif sha256(path) != digest:
            wrong.append((inside, "differs"))
    return wrong


def git(*arguments, cwd=None):
    result = subprocess.run(["git", *arguments], cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"git {' '.join(arguments[:3])} ... failed:\n{result.stderr.strip()}")


def fetch(library, files):
    url, tag = SOURCES[library]
    with tempfile.TemporaryDirectory(prefix=f"edgeist-{library}-") as work:
        clone = os.path.join(work, "clone")
        # A partial clone of one commit; the sparse checkout then downloads only the listed files.
        git("clone", "--quiet", "--filter=blob:none", "--sparse", "--depth", "1", "--branch", tag, url, clone)
        git("sparse-checkout", "set", "--no-cone", *("/" + inside for _, inside in files), cwd=clone)
        for digest, inside in files:
            source = os.path.join(clone, inside)
            if not os.path.isfile(source):
                sys.exit(f"{library} {tag} has no file {inside}")
            if sha256(source) != digest:
                sys.exit(f"{library} {tag}: {inside} is not the file of {os.path.relpath(MANIFEST)}")
            target = os.path.join(DRIVERS, library, inside)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copy2(source, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="say what is missing or differs and fetch nothing")
    arguments = parser.parse_args()
    missing = 0
    for library, files in read_manifest().items():
        url, tag = SOURCES[library]
        wrong = state(library, files)
        if not wrong:
            print(f"{library}: {len(files)} files of {tag} are there")
            continue
        if arguments.check:
            missing += 1
            listed = ", ".join(f"{path} ({what})" for path, what in wrong[:3])
            print(f"{library}: {len(wrong)} of {len(files)} files of {tag} missing or different: {listed}{', ...' if len(wrong) > 3 else ''}")
            continue
        print(f"{library}: fetching {len(files)} files of {tag} from {url}")
        fetch(library, files)
        wrong = state(library, files)
        if wrong:
            sys.exit(f"{library}: still wrong after the fetch: {wrong[:3]}")
        print(f"{library}: {len(files)} files of {tag} are there")
    if missing:
        sys.exit(f"{missing} librar{'y' if missing == 1 else 'ies'} incomplete: run {os.path.relpath(__file__)} without --check")


if __name__ == "__main__":
    main()
