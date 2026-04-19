from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import scipy.io as scio

from .paths import (
    EXPECTED_CTW1500_DIRS,
    EXPECTED_ICDAR_DIRS,
    EXPECTED_ICDAR2013_DIRS,
    EXPECTED_ICDAR2017_MLT_DIRS,
    EXPECTED_MSRA_TD500_DIRS,
    EXPECTED_TOTALTEXT_DIRS,
    ctw1500_root,
    data_root,
    ensure_repo_data_dirs,
    icdar2013_root,
    icdar2015_root,
    icdar2017_mlt_root,
    msra_td500_root,
    synthtext_root,
    totaltext_root,
)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    description: str
    required: bool


@dataclass(frozen=True)
class DownloadSource:
    label: str
    url: str


DATASETS: dict[str, DatasetSpec] = {
    "ctw1500": DatasetSpec(
        name="ctw1500",
        description="CTW-1500 curved-text benchmark used in the original CRAFT paper.",
        required=False,
    ),
    "icdar2013": DatasetSpec(
        name="icdar2013",
        description="ICDAR2013 focused-scene benchmark used in the original CRAFT paper.",
        required=False,
    ),
    "icdar2015": DatasetSpec(
        name="icdar2015",
        description="ICDAR2015 detection dataset used for baseline fine-tuning and evaluation.",
        required=True,
    ),
    "icdar2017_mlt": DatasetSpec(
        name="icdar2017_mlt",
        description="ICDAR2017-MLT multilingual benchmark used in the original CRAFT paper.",
        required=False,
    ),
    "msra_td500": DatasetSpec(
        name="msra_td500",
        description="MSRA-TD500 oriented-text benchmark used in the original CRAFT paper.",
        required=False,
    ),
    "synthtext": DatasetSpec(
        name="synthtext",
        description="Synthetic pretraining dataset used for the baseline stage-1 run.",
        required=True,
    ),
    "totaltext": DatasetSpec(
        name="totaltext",
        description="Total-Text curved-text benchmark used in the original CRAFT paper.",
        required=False,
    ),
}


DATASET_ROOTS = {
    "ctw1500": ctw1500_root,
    "icdar2013": icdar2013_root,
    "icdar2015": icdar2015_root,
    "icdar2017_mlt": icdar2017_mlt_root,
    "msra_td500": msra_td500_root,
    "synthtext": synthtext_root,
    "totaltext": totaltext_root,
}

DATASET_EXPECTED_DIRS = {
    "ctw1500": EXPECTED_CTW1500_DIRS,
    "icdar2013": EXPECTED_ICDAR2013_DIRS,
    "icdar2015": EXPECTED_ICDAR_DIRS,
    "icdar2017_mlt": EXPECTED_ICDAR2017_MLT_DIRS,
    "msra_td500": EXPECTED_MSRA_TD500_DIRS,
    "totaltext": EXPECTED_TOTALTEXT_DIRS,
}

DEFAULT_IMPORT_SOURCES = {
    "ctw1500": "/home/cmarino/datasets/craft/CTW1500",
    "icdar2013": "/home/cmarino/datasets/craft/ICDAR2013",
    "icdar2015": "/home/cmarino/datasets/craft/ICDAR2015-layout",
    "icdar2017_mlt": "/home/cmarino/datasets/craft/ICDAR2017-MLT",
    "msra_td500": "/home/cmarino/datasets/craft/MSRA-TD500",
    "synthtext": "/home/cmarino/datasets/craft/SynthText",
    "totaltext": "/home/cmarino/datasets/craft/TotalText",
}

MANUAL_PREPARE_URLS = {
    "ctw1500": "https://ctwdataset.github.io/",
    "icdar2013": "https://rrc.cvc.uab.es/?ch=2",
    "icdar2017_mlt": "https://rrc.cvc.uab.es/?ch=8",
    "msra_td500": "https://www.iapr-tc11.org/mediawiki/index.php/MSRA_Text_Detection_500_Database_(MSRA-TD500)",
    "totaltext": "https://github.com/cs-chan/Total-Text-Dataset",
}

DEFAULT_DOWNLOAD_SOURCES: dict[str, tuple[DownloadSource, ...]] = {
    "ctw1500": (),
    "icdar2013": (),
    "icdar2015": (
        DownloadSource(
            label="kaggle",
            url="https://www.kaggle.com/api/v1/datasets/download/bestofbests9/icdar2015",
        ),
    ),
    "icdar2017_mlt": (),
    "msra_td500": (),
    "synthtext": (
        DownloadSource(
            label="kaggle",
            url="https://www.kaggle.com/api/v1/datasets/download/wassefy/synthtext",
        ),
    ),
    "totaltext": (),
}


def list_datasets() -> list[DatasetSpec]:
    return [DATASETS[name] for name in sorted(DATASETS)]


def require_dataset(name: str) -> DatasetSpec:
    try:
        return DATASETS[name]
    except KeyError as exc:
        known = ", ".join(sorted(DATASETS))
        raise ValueError(f"Unknown dataset '{name}'. Known datasets: {known}") from exc


def dataset_root(name: str) -> Path:
    require_dataset(name)
    return DATASET_ROOTS[name]()


def _dataset_env_prefix(name: str) -> str:
    return name.upper()


def _dataset_env(name: str, suffix: str, fallback: str | Path) -> str:
    prefix = _dataset_env_prefix(name)
    return os.environ.get(f"{prefix}_{suffix}", str(fallback))


def _dataset_env_optional(name: str, suffix: str) -> str | None:
    prefix = _dataset_env_prefix(name)
    value = os.environ.get(f"{prefix}_{suffix}")
    return value if value not in {None, ""} else None


def _write_manifest(path: Path, values: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(f"{key}={value}\n" for key, value in values.items())
    path.write_text(content, encoding="utf-8")


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    subprocess.run(cmd, cwd=cwd, check=True)


def _extract_archive(archive_path: Path, output_dir: Path) -> None:
    shutil.unpack_archive(str(archive_path), str(output_dir))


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


def _download_archive(
    archive_path: Path,
    *,
    url: str,
    curl_config: Path | None = None,
) -> None:
    if archive_path.exists():
        return
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl"]
    if curl_config is not None:
        if not curl_config.exists():
            raise FileNotFoundError(
                f"Missing curl config for {url}: provide {curl_config}"
            )
        cmd.extend(["--config", str(curl_config)])
    cmd.extend(
        [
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
    _run(cmd)


def _download_from_sources(
    archive_path: Path,
    *,
    sources: tuple[DownloadSource, ...],
    curl_config: Path | None = None,
) -> DownloadSource:
    if archive_path.exists():
        return DownloadSource(label="existing_archive", url=str(archive_path))

    errors: list[str] = []
    for source in sources:
        try:
            _download_archive(archive_path, url=source.url, curl_config=curl_config)
            return source
        except Exception as exc:
            errors.append(f"{source.label}: {exc}")
    if errors:
        raise RuntimeError(
            "Failed to download dataset archive. Tried: " + " | ".join(errors)
        )
    raise FileNotFoundError("No download sources configured.")


def _source_candidates_for_dataset(name: str) -> tuple[DownloadSource, ...]:
    raw_env_sources = _dataset_env_optional(name, "SOURCE_URLS")
    if raw_env_sources:
        sources = [
            DownloadSource(label=f"env_{idx}", url=url.strip())
            for idx, url in enumerate(raw_env_sources.replace("\n", ",").split(","), start=1)
            if url.strip()
        ]
        return tuple(sources)
    return DEFAULT_DOWNLOAD_SOURCES.get(name, ())


def _resolve_canonical_stage_root(
    stage_root: Path,
    expected_dirs: tuple[str, ...],
) -> Path:
    if all((stage_root / dirname).exists() for dirname in expected_dirs):
        return stage_root

    children = [item for item in stage_root.iterdir() if item.is_dir()]
    if len(children) == 1 and all((children[0] / dirname).exists() for dirname in expected_dirs):
        return children[0]

    expected = ", ".join(expected_dirs)
    raise FileNotFoundError(
        f"Staged dataset at {stage_root} does not match the canonical layout. "
        f"Expected directories: {expected}"
    )


def _copy_canonical_dataset(
    name: str,
    *,
    source_root: Path,
    destination_root: Path,
    import_mode: str,
) -> str:
    expected_dirs = DATASET_EXPECTED_DIRS[name]
    layout_root = _resolve_canonical_stage_root(source_root, expected_dirs)
    resolved_mode = "copy"
    for dirname in expected_dirs:
        resolved_mode = _copy_tree(
            layout_root / dirname,
            destination_root / dirname,
            import_mode,
        )
    return resolved_mode


def _prepare_manual_dataset(name: str) -> Path:
    dataset_dir = dataset_root(name)
    expected_dirs = DATASET_EXPECTED_DIRS[name]
    root = data_root()
    stage_dir = Path(_dataset_env(name, "STAGE_DIR", root / "external" / name))
    archive_path = Path(
        _dataset_env(name, "ARCHIVE_PATH", root / "external" / f"{name}.zip")
    )
    curl_config_value = _dataset_env_optional(name, "CURL_CONFIG")
    curl_config = Path(curl_config_value) if curl_config_value else None
    source_used = ""

    if stage_dir.exists():
        layout_root = stage_dir
        archive_used = ""
        preparation_mode = "stage_dir"
    else:
        if not archive_path.exists():
            source_candidates = _source_candidates_for_dataset(name)
            if not source_candidates:
                raise FileNotFoundError(
                    f"Missing staged dataset for '{name}'. Provide either "
                    f"{_dataset_env_prefix(name)}_STAGE_DIR with canonical directories "
                    f"{expected_dirs}, {_dataset_env_prefix(name)}_ARCHIVE_PATH with an extractable archive, "
                    f"or {_dataset_env_prefix(name)}_SOURCE_URLS with one or more direct download URLs. "
                    f"Reference source: {MANUAL_PREPARE_URLS.get(name, 'manual source')}."
                )
            source_used = _download_from_sources(
                archive_path,
                sources=source_candidates,
                curl_config=curl_config,
            ).url
        stage_dir.mkdir(parents=True, exist_ok=True)
        _extract_archive(archive_path, stage_dir)
        layout_root = stage_dir
        archive_used = str(archive_path)
        preparation_mode = "archive"

    _copy_canonical_dataset(
        name,
        source_root=layout_root,
        destination_root=dataset_dir,
        import_mode="copy",
    )

    _write_manifest(
        root / "manifests" / f"{name}.download.env",
        {
            "ARCHIVE_PATH": archive_used,
            "STAGE_DIR": str(stage_dir),
            "OUTPUT_DIR": str(dataset_dir),
            "SOURCE_URL": source_used or MANUAL_PREPARE_URLS.get(name, "manual"),
            "PREPARE_MODE": preparation_mode,
        },
    )
    return dataset_dir


def _prepare_downloadable_dataset(
    *,
    name: str,
    archive_path: Path,
    stage_dir: Path,
    output_dir: Path,
    normalize: callable,
    default_curl_config: Path | None = None,
) -> Path:
    source_candidates = _source_candidates_for_dataset(name)
    curl_config_value = _dataset_env_optional(name, "CURL_CONFIG")
    curl_config = (
        Path(curl_config_value)
        if curl_config_value
        else default_curl_config
    )

    if archive_path.exists():
        source_used = str(archive_path)
    else:
        if not source_candidates:
            raise FileNotFoundError(
                f"No download sources configured for '{name}'. Set "
                f"{_dataset_env_prefix(name)}_SOURCE_URLS or {_dataset_env_prefix(name)}_ARCHIVE_PATH."
            )
        source_used = _download_from_sources(
            archive_path,
            sources=source_candidates,
            curl_config=curl_config,
        ).url

    stage_dir.mkdir(parents=True, exist_ok=True)
    _extract_archive(archive_path, stage_dir)
    normalize(stage_dir, output_dir)
    _write_manifest(
        data_root() / "manifests" / f"{name}.download.env",
        {
            "ARCHIVE_PATH": str(archive_path),
            "STAGE_DIR": str(stage_dir),
            "OUTPUT_DIR": str(output_dir),
            "SOURCE_URL": source_used,
            "PREPARE_MODE": "download",
        },
    )
    return output_dir


def _normalize_synthtext(stage_dir: Path, output_dir: Path) -> None:
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    _extract_root = stage_dir
    if not (stage_dir / "SynthText" / "gt.mat").exists() and (stage_dir / "gt.mat").exists():
        _extract_root = stage_dir.parent
    if output_dir.exists():
        shutil.rmtree(output_dir)
    if (_extract_root / "SynthText").exists():
        shutil.copytree(_extract_root / "SynthText", output_dir, symlinks=True)
    else:
        shutil.copytree(stage_dir, output_dir, symlinks=True)


def _normalize_icdar2015(stage_dir: Path, output_dir: Path) -> None:
    detection_root = stage_dir / "Detection" if (stage_dir / "Detection").exists() else stage_dir
    for dirname in EXPECTED_ICDAR_DIRS:
        src = detection_root / dirname
        dest = output_dir / dirname
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest, symlinks=True)


def prepare_dataset(name: str) -> Path:
    require_dataset(name)
    ensure_repo_data_dirs()
    root = data_root()

    if name == "synthtext":
        return _prepare_downloadable_dataset(
            name="synthtext",
            archive_path=Path(
                _dataset_env(
                    "synthtext",
                    "ARCHIVE_PATH",
                    root / "external" / "synthtext_kaggle.zip",
                )
            ),
            stage_dir=Path(
                _dataset_env("synthtext", "STAGE_DIR", root / "external" / "synthtext")
            ),
            output_dir=synthtext_root(),
            normalize=_normalize_synthtext,
            default_curl_config=Path.home() / ".kaggle" / "curl_kaggle.conf",
        )

    if name == "icdar2015":
        return _prepare_downloadable_dataset(
            name="icdar2015",
            archive_path=Path(
                _dataset_env(
                    "icdar2015",
                    "ARCHIVE_PATH",
                    root / "external" / "icdar2015.zip",
                )
            ),
            stage_dir=Path(
                _dataset_env("icdar2015", "STAGE_DIR", root / "external" / "icdar2015")
            ),
            output_dir=icdar2015_root(),
            normalize=_normalize_icdar2015,
            default_curl_config=Path.home() / ".kaggle" / "curl_kaggle.conf",
        )

    return _prepare_manual_dataset(name)


def import_dataset(name: str, import_mode: str = "auto") -> Path:
    require_dataset(name)
    ensure_repo_data_dirs()
    root = data_root()

    if name == "synthtext":
        source = Path(os.environ.get("SYNTH_SRC", DEFAULT_IMPORT_SOURCES[name]))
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

    if name == "icdar2015":
        source_root = Path(os.environ.get("ICDAR_SRC", DEFAULT_IMPORT_SOURCES[name]))
        destination_root = icdar2015_root()
        resolved_mode = "copy"
        for dirname in EXPECTED_ICDAR_DIRS:
            resolved_mode = _copy_tree(
                source_root / dirname,
                destination_root / dirname,
                import_mode,
            )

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

    source_root = Path(
        os.environ.get(
            f"{_dataset_env_prefix(name)}_SRC",
            DEFAULT_IMPORT_SOURCES[name],
        )
    )
    destination_root = dataset_root(name)
    resolved_mode = _copy_canonical_dataset(
        name,
        source_root=source_root,
        destination_root=destination_root,
        import_mode=import_mode,
    )
    _write_manifest(
        root / "manifests" / f"{name}.imported.env",
        {
            "SOURCE": str(source_root),
            "DESTINATION": str(destination_root),
            "METHOD": "local-import",
            "IMPORT_MODE": resolved_mode,
        },
    )
    return destination_root


def _validate_synthtext() -> dict[str, object]:
    dataset_root_path = synthtext_root()
    gt_path = dataset_root_path / "gt.mat"
    problems: list[str] = []
    details: dict[str, object] = {
        "root": str(dataset_root_path),
        "gt_path": str(gt_path),
    }

    if not gt_path.exists():
        problems.append(f"Missing SynthText ground truth: {gt_path}")
    else:
        gt = scio.loadmat(gt_path)
        details["imnames"] = len(gt["imnames"][0])
        details["keys"] = sorted(key for key in gt.keys() if not key.startswith("__"))

    return {
        "name": "synthtext",
        "ok": not problems,
        "problems": problems,
        "details": details,
    }


def _validate_directory_dataset(name: str) -> dict[str, object]:
    dataset_root_path = dataset_root(name)
    expected_dirs = DATASET_EXPECTED_DIRS[name]
    problems = [
        f"Missing {name} directory: {dataset_root_path / dirname}"
        for dirname in expected_dirs
        if not (dataset_root_path / dirname).exists()
    ]
    details = {
        "root": str(dataset_root_path),
        "counts": {
            dirname: sum(
                1 for item in (dataset_root_path / dirname).iterdir() if item.is_file()
            )
            for dirname in expected_dirs
            if (dataset_root_path / dirname).exists()
        },
    }
    return {"name": name, "ok": not problems, "problems": problems, "details": details}


def validate_dataset(name: str) -> dict[str, object]:
    require_dataset(name)
    if name == "synthtext":
        return _validate_synthtext()
    return _validate_directory_dataset(name)


def validate_registered_datasets(names: list[str] | None = None) -> list[dict[str, object]]:
    selected = names or [spec.name for spec in list_datasets() if spec.required]
    return [validate_dataset(name) for name in selected]
