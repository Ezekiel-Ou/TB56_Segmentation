"""Download, verify and unpack Zenodo record 25041249."""
import argparse
import hashlib
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path


ARCHIVE_NAME = "TopBrain_Data_Release_TB56_Stenosis_121026.zip"
ARCHIVE_SIZE = 1_959_590_196
ARCHIVE_MD5 = "10eb41c0f499eb22bd4a02525b43b414"
URL = f"https://zenodo.org/records/25041249/files/{ARCHIVE_NAME}"


def verify_archive(path):
    if path.stat().st_size != ARCHIVE_SIZE:
        raise ValueError(f"Unexpected archive size: {path}")
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "md5").hexdigest()
    if checksum != ARCHIVE_MD5:
        raise ValueError(f"Zenodo MD5 mismatch: {path}")


def extract_archive(archive):
    release_name = archive.stem
    output = archive.parent / release_name
    with zipfile.ZipFile(archive) as bundle:
        files = [member for member in bundle.infolist() if not member.is_dir()]
        for member in files:
            path = Path(member.filename)
            if path.parts[0] != release_name or ".." in path.parts:
                raise ValueError(f"Unexpected archive path: {member.filename}")
        if output.exists():
            if all(
                (archive.parent / f.filename).is_file()
                and (archive.parent / f.filename).stat().st_size == f.file_size
                for f in files
            ):
                return output
            raise ValueError(f"Incomplete release at {output}. Move it aside before extracting.")
        with tempfile.TemporaryDirectory(dir=archive.parent) as stage:
            # Reading each member also checks its CRC.
            bundle.extractall(stage)
            shutil.move(Path(stage) / release_name, output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    archive = args.data / ARCHIVE_NAME
    if not archive.exists():
        partial = archive.with_suffix(".zip.part")
        if not partial.exists() or partial.stat().st_size < ARCHIVE_SIZE:
            subprocess.run([
                "curl", "--fail", "--location", "--show-error", "--retry", "5",
                "--continue-at", "-", "--output", str(partial), URL,
            ], check=True)
        verify_archive(partial)
        partial.rename(archive)
    else:
        verify_archive(archive)
    print(extract_archive(archive))


if __name__ == "__main__":
    main()
