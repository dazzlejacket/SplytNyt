"""Package an existing Windows application build into one setup executable.

Usage: python scripts/build_installer.py --app-dir dist/SplytNyt
Requires Inno Setup 6 or newer. The installer bundles all runtime files.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent.parent


def find_compiler() -> str:
    candidates = [shutil.which("ISCC.exe")]
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
        if base:
            candidates.extend(str(Path(base) / folder / "ISCC.exe") for folder in ("Inno Setup 7", "Inno Setup 6"))
    local = os.environ.get("LOCALAPPDATA")
    if local:
        candidates.extend(str(Path(local) / "Programs" / folder / "ISCC.exe") for folder in ("Inno", "Inno Setup 7", "Inno Setup 6"))
    return next((c for c in candidates if c and Path(c).is_file()), "")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-dir", type=Path, default=ROOT / "dist" / "SplytNyt")
    parser.add_argument("--compiler", default=find_compiler())
    parser.add_argument("--output-dir", type=Path, default=ROOT / "release")
    parser.add_argument("--filename", help="Output filename without .exe")
    parser.add_argument("--verification", action="store_true", help="Use a separate installer identity for isolated install/uninstall verification")
    args = parser.parse_args()
    app_dir = args.app_dir.resolve()
    if not (app_dir / "SplytNyt.exe").is_file() or not (app_dir / "_internal").is_dir():
        parser.error("The complete application build is missing; build it with PyInstaller first.")
    if not args.compiler or not Path(args.compiler).is_file():
        parser.error("Inno Setup compiler not found; install Inno Setup or pass --compiler PATH.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    command = [str(args.compiler), "/Qp", f"/DAppSourceDir={app_dir}", f"/O{args.output_dir.resolve()}"]
    if args.verification:
        command.extend(["/DSetupAppId=SplytNyt.InstallerVerification", "/FSplytNyt-installation-check"])
    elif args.filename:
        command.append(f"/F{args.filename}")
    command.append(str(ROOT / "scripts" / "installer" / "SplytNyt.iss"))
    return subprocess.run(command, cwd=ROOT).returncode


if __name__ == "__main__":
    raise SystemExit(main())
