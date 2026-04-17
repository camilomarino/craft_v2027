from __future__ import annotations

import os
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path

import scipy.io as scio

from .paths import EXPECTED_ICDAR_DIRS, data_root, ensure_repo_data_dirs, icdar2015_root, synthtext_root


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    description: str
    required: bool


DATASETS: dict[str, DatasetSpec] = {
    "synthtext": DatasetSpec(
        name="synthtext",
        description="Synthetic pretraining dataset used for the baseline stage-1 run.",
        required=True,
    ),
    "icdar2015": DatasetSpec(
        name="icdar2015",
        description="ICDAR2015 detection dataset used for baseline fine-tuning and evaluation.",
        required=True,
    ),
}


def list_datasets() -> list[DatasetSpec]:
    return [DATASETS[name] for name in sorted(DATASETS)]


def require_dataset(name: str) -> DatasetSpec:
    try:
        return DATASETS[name]
    except KeyError as exc:
        known = ", ".join(sorted(DATASETS))
        raise ValueError(f"Unknown dataset '{name}'. Known datasets: {known}") from exc


def _write_manifest(path: Path, values: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(f"{key}={value}\n" for key, value in values.items())
    path.write_text(content, encoding="utf-8")


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    subprocess.run(cmd, cwd=cwd, check=True)


def _extract_zip(archive_path: Path, output_dir: Path) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(output_dir)


def _copy_tree(src: Path, dest: Path, import_mode: str) -> str:
    if not src.exists():
        raise FileNotFoundError(f"Missing source: {src}")

    if dest.exists() or dest.is_symlink():
        if dest.is_dir() and not dest.is_symlink():
            shutil.rmtree(dest)
        else:
            dest.unlink()

    dest.parent.mkdir(parents=True, exist_ok=True)

    if import_mode == "hardlink":
        _run(["cp", "-a", "-l", str(src), str(dest)])
        return "hardlink"
    if import_mode == "symlink":
        _run(["ln", "-s", str(src), str(dest)])
        return "symlink"
    if import_mode == "copy":
        shutil.copytree(src, dest, symlinks=True)
        return "copy"
    if import_mode != "auto":
        raise ValueError(f"Unsupported import mode: {import_mode}")

    try:
        _run(["cp", "-a", "-l", str(src), str(dest)])
        return "hardlink"
    except subprocess.CalledProcessError:
        pass

    try:
        _run(["ln", "-s", str(src), str(dest)])
        return "symlink"
    except subprocess.CalledProcessError:
        pass

    shutil.copytree(src, dest, symlinks=True)
    return "copy"


def _download_archive(archive_path: Path, url: str, curl_config: Path) -> None:
    if archive_path.exists():
        return
    if not curl_config.exists():
        raise FileNotFoundError(
            f"Missing archive and curl config: set ARCHIVE_PATH to an existing file or provide {curl_config}"
        )
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            "curl",
            "--config",
            str(curl_config),
            "-L",
            "--fail",
            "--retry",
            "5",
            "--retry-delay",
            "20",
            "-C",
            "-",
            "-o",
            str(archive_path),
            url,
        ]
    )


def prepare_dataset(name: str) -> Path:
    require_dataset(name)
    ensure_repo_data_dirs()
    root = data_root()

    if name == "synthtext":
        out_dir = synthtext_root().parent
        archive_path = Path(os.environ.get("ARCHIVE_PATH", root / "external" / "synthtext_kaggle.zip"))
        url = os.environ.get(
            "KAGGLE_URL",
            "https://www.kaggle.com/api/v1/datasets/download/wassefy/synthtext",
        )
        curl_config = Path(os.environ.get("CURL_CONFIG", Path.home() / ".kaggle" / "curl_kaggle.conf"))

        _download_archive(archive_path, url, curl_config)
        out_dir.mkdir(parents=True, exist_ok=True)
        _extract_zip(archive_path, out_dir)

        manifest = root / "manifests" / "synthtext.download.env"
        _write_manifest(
            manifest,
            {
                "ARCHIVE_PATH": str(archive_path),
                "OUTPUT_DIR": str(out_dir),
                "SOURCE_URL": url,
            },
        )
        return synthtext_root()

    stage_dir = Path(os.environ.get("STAGE_DIR", root / "external" / "icdar2015"))
    archive_path = Path(os.environ.get("ARCHIVE_PATH", root / "external" / "icdar2015.zip"))
    url = os.environ.get(
        "KAGGLE_URL",
        "https://www.kaggle.com/api/v1/datasets/download/bestofbests9/icdar2015",
    )
    curl_config = Path(os.environ.get("CURL_CONFIG", Path.home() / ".kaggle" / "curl_kaggle.conf"))

    _download_archive(archive_path, url, curl_config)
    stage_dir.mkdir(parents=True, exist_ok=True)
    _extract_zip(archive_path, stage_dir)

    raw_dir = icdar2015_root()
    for dirname in EXPECTED_ICDAR_DIRS:
        src = stage_dir / "Detection" / dirname
        dest = raw_dir / dirname
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest, symlinks=True)

    manifest = root / "manifests" / "icdar2015.download.env"
    _write_manifest(
        manifest,
        {
            "ARCHIVE_PATH": str(archive_path),
            "STAGE_DIR": str(stage_dir),
            "OUTPUT_DIR": str(raw_dir),
            "SOURCE_URL": url,
        },
    )
    return raw_dir


def import_dataset(name: str, import_mode: str = "auto") -> Path:
    require_dataset(name)
    ensure_repo_data_dirs()
    root = data_root()

    if name == "synthtext":
        source = Path(os.environ.get("SYNTH_SRC", "/home/cmarino/datasets/craft/SynthText"))
        destination = synthtext_root()
        resolved_mode = _copy_tree(source, destination, import_mode)
        _write_manifest(
            root / "manifests" / "synthtext.imported.env",
            {
                "SOURCE": str(source),
                "DESTINATION": str(destination),
                "METHOD": "local-import",
                "IMPORT_MODE": resolved_mode,
            },
        )
        return destination

    source_root = Path(os.environ.get("ICDAR_SRC", "/home/cmarino/datasets/craft/ICDAR2015-layout"))
    destination_root = icdar2015_root()
    resolved_mode = "copy"
    for dirname in EXPECTED_ICDAR_DIRS:
        resolved_mode = _copy_tree(source_root / dirname, destination_root / dirname, import_mode)

    _write_manifest(
        root / "manifests" / "icdar2015.imported.env",
        {
            "SOURCE": str(source_root),
            "DESTINATION": str(destination_root),
            "METHOD": "local-import",
            "IMPORT_MODE": resolved_mode,
        },
    )
    return destination_root


def validate_dataset(name: str) -> dict[str, object]:
    require_dataset(name)

    if name == "synthtext":
        dataset_root = synthtext_root()
        gt_path = dataset_root / "gt.mat"
        problems: list[str] = []
        details: dict[str, object] = {"root": str(dataset_root), "gt_path": str(gt_path)}

        if not gt_path.exists():
            problems.append(f"Missing SynthText ground truth: {gt_path}")
        else:
            gt = scio.loadmat(gt_path)
            details["imnames"] = len(gt["imnames"][0])
            details["keys"] = sorted(key for key in gt.keys() if not key.startswith("__"))

        return {"name": name, "ok": not problems, "problems": problems, "details": details}

    dataset_root = icdar2015_root()
    problems = [f"Missing ICDAR2015 directory: {dataset_root / dirname}" for dirname in EXPECTED_ICDAR_DIRS if not (dataset_root / dirname).exists()]
    details = {
        "root": str(dataset_root),
        "counts": {
            dirname: sum(1 for item in (dataset_root / dirname).iterdir() if item.is_file())
            for dirname in EXPECTED_ICDAR_DIRS
            if (dataset_root / dirname).exists()
        },
    }
    return {"name": name, "ok": not problems, "problems": problems, "details": details}


def validate_registered_datasets(names: list[str] | None = None) -> list[dict[str, object]]:
    selected = names or [spec.name for spec in list_datasets() if spec.required]
    return [validate_dataset(name) for name in selected]
