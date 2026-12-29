"""Build a self-contained archive and verify the extracted CLI on its target OS."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "src/Switchyard/Switchyard.csproj"
TARGETS = ("linux-x64", "osx-arm64", "win-x64")


def release_tag():
    version = ET.parse(PROJECT).findtext("PropertyGroup/Version", "")
    if not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", version):
        raise SystemExit("Set Version in Switchyard.csproj to MAJOR.MINOR.PATCH.")
    tag = "v" + version
    requested = os.environ.get("RELEASE_TAG")
    if requested and requested != tag:
        raise SystemExit(f"Tag {requested!r} does not match project version {tag}.")
    return tag


def package(rid, cross):
    tag = release_tag()
    win = rid == "win-x64"
    name = f"switchyard-{tag}-{rid}"
    command = "switchyard.exe" if win else "switchyard"
    output = ROOT / "artifacts"
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        work = Path(tmp)
        publish = work / "publish"
        subprocess.run(["dotnet", "publish", PROJECT, "-c", "Release", "-r", rid,
                        "--self-contained", "true", "-p:PublishProfile=Portable",
                        "-warnaserror", "-o", publish], check=True, cwd=ROOT)
        # Stage only the executable, notices and quickstart. Never ship local weights.
        folder = work / name
        folder.mkdir()
        (publish / ("Switchyard.exe" if win else "Switchyard")).rename(folder / command)
        shutil.copyfile(ROOT / "LICENSE", folder / "LICENSE")
        (folder / "notices").mkdir()
        for runtime in ("Microsoft.NETCore.App", "Microsoft.AspNetCore.App"):
            for kind in ("LICENSE", "THIRD-PARTY-NOTICES"):
                file = f"{runtime}-{kind}.txt"
                shutil.copyfile(publish / "notices" / file, folder / "notices" / file)
        prefix = ".\\" if win else "./"
        (folder / "README.txt").write_text(
            f"Switchyard {tag} for {rid}\n\n"
            f"{prefix}{command} --version\n"
            f"{prefix}{command} --help\n"
            f"{prefix}{command} search Qwen3-0.6B\n"
            f"{prefix}{command} pull Qwen/Qwen3-0.6B-GGUF --revision 23749fefcc72300e3a2ad315e1317431b06b590a\n"
            f"{prefix}{command} run Qwen3-0.6B-Q8_0 --chat\n\n"
            "The .NET runtime is included. The example downloads 610 MiB to ./models.\n"
            f"https://github.com/gregbuehler/switchyard/tree/{tag}#quickstart\n",
            encoding="utf-8")
        archive = Path(shutil.make_archive(str(work / name), "zip" if win else "gztar",
                                           root_dir=work, base_dir=name))
        if not cross:
            extracted = work / "unpacked"
            shutil.unpack_archive(archive, extracted)
            binary = extracted / name / command
            subprocess.run(["dotnet", "test", "tests/Switchyard.Tests", "-c", "Release",
                            "--filter", "FullyQualifiedName~Switchyard.Tests.CliTests.",
                            "--", "RunConfiguration.TreatNoTestsAsError=true"],
                           check=True, cwd=ROOT, env=dict(os.environ, SWITCHYARD_TEST_BINARY=str(binary)))
        result = output / archive.name
        archive.replace(result)
        print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rid", choices=TARGETS)
    parser.add_argument("--cross", action="store_true", help="Skip execution when targeting another OS.")
    args = parser.parse_args()
    package(args.rid, args.cross)
