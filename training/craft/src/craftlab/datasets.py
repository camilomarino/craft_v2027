from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import scipy.io as scio

from .paths import (
    EXPECTED_CTW1500_DIRS,
    EXPECTED_DDI100_DIRS,
    EXPECTED_ICDAR_DIRS,
    EXPECTED_ICDAR2013_DIRS,
    EXPECTED_ICDAR2017_MLT_DIRS,
    EXPECTED_MSRA_TD500_DIRS,
    EXPECTED_TOTALTEXT_DIRS,
    ctw1500_root,
    data_root,
    ddi100_root,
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


DDI100_PUBLIC_URL = "https://disk.360.yandex.kz/d/3p5nGPF_HFZwgw"
YANDEX_PUBLIC_RESOURCES_URL = "https://cloud-api.yandex.net/v1/disk/public/resources"
YANDEX_PUBLIC_DOWNLOAD_URL = (
    "https://cloud-api.yandex.net/v1/disk/public/resources/download"
)


DATASETS: dict[str, DatasetSpec] = {
    "ctw1500": DatasetSpec(
        name="ctw1500",
        description="CTW-1500 curved-text benchmark used in the original CRAFT paper.",
        required=False,
    ),
    "ddi100": DatasetSpec(
        name="ddi100",
        description="DDI-100 synthetic document dataset with word and character boxes.",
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
    "ddi100": ddi100_root,
    "icdar2013": icdar2013_root,
    "icdar2015": icdar2015_root,
    "icdar2017_mlt": icdar2017_mlt_root,
    "msra_td500": msra_td500_root,
    "synthtext": synthtext_root,
    "totaltext": totaltext_root,
}

DATASET_EXPECTED_DIRS = {
    "ctw1500": EXPECTED_CTW1500_DIRS,
    "ddi100": EXPECTED_DDI100_DIRS,
    "icdar2013": EXPECTED_ICDAR2013_DIRS,
    "icdar2015": EXPECTED_ICDAR_DIRS,
    "icdar2017_mlt": EXPECTED_ICDAR2017_MLT_DIRS,
    "msra_td500": EXPECTED_MSRA_TD500_DIRS,
    "totaltext": EXPECTED_TOTALTEXT_DIRS,
}

DEFAULT_IMPORT_SOURCES = {
    "ctw1500": "/home/cmarino/datasets/craft/CTW1500",
    "ddi100": "/home/cmarino/datasets/craft/DDI-100",
    "icdar2013": "/home/cmarino/datasets/craft/ICDAR2013",
    "icdar2015": "/home/cmarino/datasets/craft/ICDAR2015-layout",
    "icdar2017_mlt": "/home/cmarino/datasets/craft/ICDAR2017-MLT",
    "msra_td500": "/home/cmarino/datasets/craft/MSRA-TD500",
    "synthtext": "/home/cmarino/datasets/craft/SynthText",
    "totaltext": "/home/cmarino/datasets/craft/TotalText",
}

MANUAL_PREPARE_URLS = {
    "ctw1500": "https://ctwdataset.github.io/",
    "ddi100": "https://github.com/machine-intelligence-laboratory/DDI-100/tree/master/dataset",
    "icdar2013": "https://rrc.cvc.uab.es/?ch=2",
    "icdar2017_mlt": "https://rrc.cvc.uab.es/?ch=8",
    "msra_td500": "https://www.iapr-tc11.org/mediawiki/index.php/MSRA_Text_Detection_500_Database_(MSRA-TD500)",
    "totaltext": "https://github.com/cs-chan/Total-Text-Dataset",
}

DEFAULT_DOWNLOAD_SOURCES: dict[str, tuple[DownloadSource, ...]] = {
    "ctw1500": (),
    "ddi100": (
        DownloadSource(label="yandex_public_folder", url=DDI100_PUBLIC_URL),
    ),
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


def _json_get(url: str, params: dict[str, str]) -> dict:
    request_url = f"{url}?{urlencode(params)}"
    with urlopen(request_url, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def _yandex_public_items(public_url: str) -> list[dict]:
    items: list[dict] = []
    limit = 100
    offset = 0
    while True:
        payload = _json_get(
            YANDEX_PUBLIC_RESOURCES_URL,
            {
                "public_key": public_url,
                "limit": str(limit),
                "offset": str(offset),
            },
        )
        embedded = payload.get("_embedded", {})
        batch = list(embedded.get("items", []))
        items.extend(batch)
        total = int(embedded.get("total", len(items)))
        if not batch or len(items) >= total:
            return items
        offset += len(batch)


def _yandex_download_href(public_url: str, path: str) -> str:
    payload = _json_get(
        YANDEX_PUBLIC_DOWNLOAD_URL,
        {
            "public_key": public_url,
            "path": path,
        },
    )
    href = payload.get("href")
    if not href:
        raise RuntimeError(f"Yandex did not return a download href for {path}.")
    return str(href)


def _format_bytes(value: int | float | None) -> str:
    if value is None:
        return "unknown"
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(size) < 1024.0 or unit == "TiB":
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TiB"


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
    expected_size: int | None = None,
) -> None:
    if archive_path.exists():
        if expected_size is None or archive_path.stat().st_size >= expected_size:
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


def _download_ddi100_file(
    *,
    public_url: str,
    remote_path: str,
    destination: Path,
    expected_size: int | None,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    existing_size = destination.stat().st_size if destination.exists() else 0
    if expected_size:
        percent = min(existing_size / expected_size * 100.0, 100.0)
        print(
            "ddi100 download file "
            f"path={remote_path} existing={_format_bytes(existing_size)} "
            f"expected={_format_bytes(expected_size)} percent={percent:.2f}%",
            flush=True,
        )
    else:
        print(
            "ddi100 download file "
            f"path={remote_path} existing={_format_bytes(existing_size)} "
            "expected=unknown",
            flush=True,
        )
    href = _yandex_download_href(public_url, remote_path)
    _download_archive(destination, url=href, expected_size=expected_size)
    final_size = destination.stat().st_size
    if expected_size:
        percent = min(final_size / expected_size * 100.0, 100.0)
        print(
            "ddi100 download complete "
            f"path={remote_path} size={_format_bytes(final_size)} "
            f"percent={percent:.2f}%",
            flush=True,
        )
    else:
        print(
            f"ddi100 download complete path={remote_path} size={_format_bytes(final_size)}",
            flush=True,
        )


def _extract_ddi100_part(archive_path: Path, books_dir: Path) -> Path:
    part_dir = books_dir / archive_path.stem
    marker = part_dir / ".extract_complete"
    if marker.exists():
        print(
            f"ddi100 extract skip archive={archive_path.name} target={part_dir}",
            flush=True,
        )
        return part_dir
    if part_dir.exists():
        shutil.rmtree(part_dir)
    part_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"ddi100 extract start archive={archive_path.name} target={part_dir}",
        flush=True,
    )
    _extract_archive(archive_path, part_dir)
    marker.write_text(archive_path.name + "\n", encoding="utf-8")
    print(
        f"ddi100 extract complete archive={archive_path.name} target={part_dir}",
        flush=True,
    )
    return part_dir


def _prepare_ddi100() -> Path:
    root = ddi100_root()
    download_dir = root / ".download"
    books_dir = root / "books"
    public_url = _dataset_env("ddi100", "PUBLIC_URL", DDI100_PUBLIC_URL)
    items = _yandex_public_items(public_url)
    file_items = sorted(
        [
            item
            for item in items
            if str(item.get("name", "")).endswith(".zip")
            or str(item.get("name", "")) in {"train.pickle", "test.pickle"}
        ],
        key=lambda item: str(item["name"]),
    )
    if not file_items:
        raise RuntimeError(f"No DDI-100 downloadable files found at {public_url}.")

    def destination_for(filename: str) -> Path:
        return download_dir / filename if filename.endswith(".zip") else root / filename

    total_expected = sum(int(item.get("size") or 0) for item in file_items)
    total_existing = 0
    for item in file_items:
        expected_size = int(item.get("size") or 0)
        destination = destination_for(str(item["name"]))
        if destination.exists():
            total_existing += min(destination.stat().st_size, expected_size or destination.stat().st_size)
    global_percent = (
        total_existing / total_expected * 100.0 if total_expected else 0.0
    )
    print(
        "ddi100 download plan "
        f"files={len(file_items)} expected={_format_bytes(total_expected)} "
        f"existing={_format_bytes(total_existing)} percent={global_percent:.2f}% "
        f"root={root}",
        flush=True,
    )

    downloaded: list[dict[str, str]] = []
    for file_index, item in enumerate(file_items, start=1):
        filename = str(item["name"])
        expected_size = int(item.get("size") or 0) or None
        remote_path = f"/{filename}"
        destination = destination_for(filename)
        if total_expected:
            current_existing = 0
            for current_item in file_items:
                current_filename = str(current_item["name"])
                current_expected = int(current_item.get("size") or 0)
                current_destination = destination_for(current_filename)
                if current_destination.exists():
                    current_existing += min(
                        current_destination.stat().st_size,
                        current_expected or current_destination.stat().st_size,
                    )
            global_percent = current_existing / total_expected * 100.0
        else:
            global_percent = 0.0
        print(
            "ddi100 progress "
            f"file={file_index}/{len(file_items)} name={filename} "
            f"global_percent={global_percent:.2f}%",
            flush=True,
        )
        _download_ddi100_file(
            public_url=public_url,
            remote_path=remote_path,
            destination=destination,
            expected_size=expected_size,
        )
        if filename.endswith(".zip"):
            extracted_dir = _extract_ddi100_part(destination, books_dir)
        else:
            extracted_dir = root
        downloaded.append(
            {
                "name": filename,
                "path": str(destination),
                "size_bytes": str(destination.stat().st_size),
                "extracted_to": str(extracted_dir),
            }
        )

    manifest_json = root / "download_manifest.json"
    manifest_json.write_text(
        json.dumps(
            {
                "dataset": "ddi100",
                "source_url": public_url,
                "root": str(root),
                "download_dir": str(download_dir),
                "books_dir": str(books_dir),
                "files": downloaded,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    _write_manifest(
        data_root() / "manifests" / "ddi100.download.env",
        {
            "PUBLIC_URL": public_url,
            "OUTPUT_DIR": str(root),
            "DOWNLOAD_DIR": str(download_dir),
            "BOOKS_DIR": str(books_dir),
            "MANIFEST_JSON": str(manifest_json),
            "PREPARE_MODE": "yandex_public_folder",
        },
    )
    return root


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

    if name == "ddi100":
        return _prepare_ddi100()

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

    if name == "ddi100":
        source_root = Path(
            os.environ.get("DDI100_SRC", DEFAULT_IMPORT_SOURCES[name])
        )
        destination_root = ddi100_root()
        resolved_mode = _copy_tree(
            source_root / "books",
            destination_root / "books",
            import_mode,
        )
        for filename in ("train.pickle", "test.pickle"):
            src = source_root / filename
            dest = destination_root / filename
            if src.exists():
                if dest.exists() or dest.is_symlink():
                    dest.unlink()
                shutil.copy2(src, dest)
        _write_manifest(
            root / "manifests" / "ddi100.imported.env",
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


def _validate_ddi100() -> dict[str, object]:
    dataset_root_path = ddi100_root()
    books_dir = dataset_root_path / "books"
    problems: list[str] = []
    if not books_dir.exists():
        problems.append(f"Missing DDI-100 books directory: {books_dir}")
    for filename in ("train.pickle", "test.pickle"):
        if not (dataset_root_path / filename).exists():
            problems.append(f"Missing DDI-100 split file: {dataset_root_path / filename}")

    book_dirs = sorted(item for item in books_dir.glob("*") if item.is_dir()) if books_dir.exists() else []
    complete_markers = sum(1 for item in book_dirs if (item / ".extract_complete").exists())
    gen_imgs_dirs = sorted(books_dir.glob("**/gen_imgs")) if books_dir.exists() else []
    gen_boxes_dirs = sorted(books_dir.glob("**/gen_boxes")) if books_dir.exists() else []
    if books_dir.exists() and not book_dirs:
        problems.append(f"DDI-100 books directory is empty: {books_dir}")
    if book_dirs and not gen_imgs_dirs:
        problems.append("No DDI-100 book contains gen_imgs/.")
    if book_dirs and not gen_boxes_dirs:
        problems.append("No DDI-100 book contains gen_boxes/.")

    details = {
        "root": str(dataset_root_path),
        "books_dir": str(books_dir),
        "book_count": len(book_dirs),
        "complete_extract_count": complete_markers,
        "gen_imgs_dir_count": len(gen_imgs_dirs),
        "gen_boxes_dir_count": len(gen_boxes_dirs),
        "train_pickle": str(dataset_root_path / "train.pickle"),
        "test_pickle": str(dataset_root_path / "test.pickle"),
    }
    return {"name": "ddi100", "ok": not problems, "problems": problems, "details": details}


def validate_dataset(name: str) -> dict[str, object]:
    require_dataset(name)
    if name == "synthtext":
        return _validate_synthtext()
    if name == "ddi100":
        return _validate_ddi100()
    return _validate_directory_dataset(name)


def validate_registered_datasets(names: list[str] | None = None) -> list[dict[str, object]]:
    selected = names or [spec.name for spec in list_datasets() if spec.required]
    return [validate_dataset(name) for name in selected]
