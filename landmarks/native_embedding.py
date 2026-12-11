# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Offline LGPL-2.1-or-later build (Baran & Popovic, SIGGRAPH 2007).

MOTIONROOM_RIG_EMBEDDING_EXE selects a user-built compatible client/DLL pair.
Neither that pair nor a user's replacement DLL in our cache is overwritten.
"""

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess


SOURCE = Path(__file__).with_name("native")


def build_embedding(cache_directory=None):
    override = os.environ.get("MOTIONROOM_RIG_EMBEDDING_EXE")
    if override:
        exe = Path(override).resolve()
        library = exe.with_name("motionroom_embedding_native.dll")
        if not exe.is_file() or not library.is_file():
            raise ValueError(
                "The selected embedding client and adjacent replacement DLL must exist."
            )
        return exe, {
            "selection": "user_supplied",
            "executable": str(exe),
            "exe_sha256": sha256(exe.read_bytes()).hexdigest(),
            "library_sha256": sha256(library.read_bytes()).hexdigest(),
            "library_license": "LGPL-2.1-or-later",
            "rebuilt": False,
        }
    files = sorted(
        [
            SOURCE / "embedding_cli.cpp",
            *list(SOURCE.glob("*.h")),
            *list((SOURCE / "pinocchio").glob("*.cpp")),
            *list((SOURCE / "pinocchio").glob("*.h")),
        ]
    )
    digest = sha256()
    for path in files:
        digest.update(path.relative_to(SOURCE).as_posix().encode())
        digest.update(path.read_bytes())
    fingerprint = digest.hexdigest()
    base = Path(
        cache_directory
        or os.environ.get("MOTIONROOM_RIG_NATIVE_CACHE")
        or Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache"))
        / "MotionRoomCharacterRig"
        / "native"
    )
    target = (base / fingerprint[:20]).resolve()
    exe = target / "motionroom_embedding.exe"
    library = target / "motionroom_embedding_native.dll"
    receipt = target / "build.json"
    if exe.is_file() and library.is_file() and receipt.is_file():
        record = json.loads(receipt.read_text())
        actual_exe = sha256(exe.read_bytes()).hexdigest()
        actual_library = sha256(library.read_bytes()).hexdigest()
        if record.get("source_sha256") == fingerprint:
            return exe, {
                **record,
                "exe_sha256": actual_exe,
                "library_sha256": actual_library,
                "rebuilt": False,
                "user_replaced_binary": actual_exe != record.get("exe_sha256")
                or actual_library != record.get("library_sha256"),
            }
    if exe.exists() or library.exists():
        raise ValueError(
            "An incomplete/custom native cache exists and was preserved. "
            "Select it with MOTIONROOM_RIG_EMBEDDING_EXE or choose a fresh cache directory: "
            + str(target)
        )
    if os.name != "nt":
        raise ValueError(
            "This packaged build tool currently requires the installed Windows MSVC tools."
        )
    vswhere = (
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        / "Microsoft Visual Studio"
        / "Installer"
        / "vswhere.exe"
    )
    if not vswhere.is_file():
        raise ValueError(
            "No installed MSVC discovery tool. No compiler is downloaded automatically."
        )
    result = subprocess.run(
        [
            str(vswhere),
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    setup = Path(result.stdout.strip()) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    if not setup.is_file():
        raise ValueError(
            "Existing Visual Studio C++ tools are required. No dependency upgrade was attempted."
        )
    target.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(target).free < 256 * 1024**2:
        raise ValueError(
            "At least 256 MiB free space is required for native compiler intermediates."
        )
    quote = lambda p: '"' + str(p) + '"'
    common = (
        "/nologo /O2 /MD /EHsc /std:c++14 /D_SILENCE_STDEXT_HASH_DEPRECATION_WARNINGS"
    )
    sources = " ".join(
        quote(p) for p in files if p.suffix == ".cpp" and p.name != "embedding_cli.cpp"
    )
    commands = [
        f"call {quote(setup)} >nul",
        f"cl {common} /DPINOCCHIO_EXPORTS /LD {sources} /Fe:{quote(library)} /link /IMPLIB:{quote(target / 'motionroom_embedding_native.lib')}",
        f"cl {common} {quote(SOURCE / 'embedding_cli.cpp')} {quote(target / 'motionroom_embedding_native.lib')} /Fe:{quote(exe)}",
    ]
    script = target / "build.cmd"
    script.write_text(
        "@echo off\n" + ("\nif errorlevel 1 exit /b 1\n".join(commands)) + "\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        'cmd.exe /d /s /c ""' + str(script) + '""',
        cwd=target,
        capture_output=True,
        text=True,
        errors="replace",
    )
    (target / "build.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode or not exe.is_file() or not library.is_file():
        raise ValueError(
            "Native build failed using the existing compiler: "
            + str(target / "build.log")
            + "\n"
            + result.stdout[-2500:]
            + result.stderr[-1000:]
        )
    record = {
        "source_sha256": fingerprint,
        "compiler_setup": str(setup),
        "exe_sha256": sha256(exe.read_bytes()).hexdigest(),
        "library_sha256": sha256(library.read_bytes()).hexdigest(),
        "upstream_revision": "814aae71bbca70a07aca82440fd382e5a7143440",
        "library_license": "LGPL-2.1-or-later",
        "vendor_binary_loaded": False,
    }
    receipt.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return exe, {**record, "rebuilt": True}
