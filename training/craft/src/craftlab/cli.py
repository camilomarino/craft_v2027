from __future__ import annotations

import sys
from typing import Annotated

import typer

from .datasets import (
    import_dataset,
    list_datasets,
    prepare_dataset,
    validate_registered_datasets,
)
from .experiments import list_experiments, load_experiment
from .paths import data_root, repo_root, training_root
from .runners import run_stage

app = typer.Typer(
    help="Unified dataset/train/eval workflow for the CRAFT baseline.",
    no_args_is_help=True,
)
dataset_app = typer.Typer(help="Manage baseline datasets.", no_args_is_help=True)
train_app = typer.Typer(
    help="Launch staged training experiments.", no_args_is_help=True
)
eval_app = typer.Typer(help="Run experiment evaluation.", no_args_is_help=True)

app.add_typer(dataset_app, name="dataset")
app.add_typer(train_app, name="train")
app.add_typer(eval_app, name="eval")


def _default_python() -> str:
    return sys.executable or "python3"


def _report_validation_failures(dataset_names: list[str]) -> None:
    statuses = validate_registered_datasets(dataset_names)
    failures = [status for status in statuses if not status["ok"]]
    if not failures:
        return
    for status in failures:
        for problem in status["problems"]:
            typer.echo(problem, err=True)
    raise typer.Exit(code=1)


@dataset_app.command("list")
def dataset_list() -> None:
    for spec in list_datasets():
        suffix = " (required)" if spec.required else ""
        typer.echo(f"{spec.name}{suffix}: {spec.description}")


@dataset_app.command("prepare")
def dataset_prepare(
    datasets: Annotated[
        list[str], typer.Argument(help="One or more dataset names to prepare.")
    ],
) -> None:
    for name in datasets:
        path = prepare_dataset(name)
        typer.echo(f"prepared {name}: {path}")


@dataset_app.command("import")
def dataset_import(
    datasets: Annotated[
        list[str], typer.Argument(help="One or more dataset names to import.")
    ],
    mode: Annotated[
        str,
        typer.Option(
            "--mode",
            help="How to materialize imported data inside data/raw/.",
            case_sensitive=False,
        ),
    ] = "auto",
) -> None:
    allowed_modes = {"auto", "hardlink", "symlink", "copy"}
    normalized_mode = mode.lower()
    if normalized_mode not in allowed_modes:
        raise typer.BadParameter(
            f"mode must be one of: {', '.join(sorted(allowed_modes))}"
        )
    for name in datasets:
        path = import_dataset(name, import_mode=normalized_mode)
        typer.echo(f"imported {name}: {path}")


@dataset_app.command("validate")
def dataset_validate(
    datasets: Annotated[
        list[str], typer.Argument(help="Optional dataset names to validate.")
    ] = [],
) -> None:
    statuses = validate_registered_datasets(datasets or None)
    overall_ok = True

    typer.echo(f"repo_root: {repo_root()}")
    typer.echo(f"training_root: {training_root()}")
    typer.echo(f"data_root: {data_root()}")

    for status in statuses:
        typer.echo(f"[{status['name']}]")
        if status["ok"]:
            for key, value in status["details"].items():
                typer.echo(f"{key}: {value}")
        else:
            overall_ok = False
            for problem in status["problems"]:
                typer.echo(problem, err=True)

    if not overall_ok:
        raise typer.Exit(code=1)


@train_app.command("list")
def train_list() -> None:
    for experiment in list_experiments():
        stages = (
            ", ".join(stage.name for stage in experiment.train_stages)
            or "<no train stages>"
        )
        typer.echo(f"{experiment.name}: {experiment.description}")
        typer.echo(f"  train_stages: {stages}")


@train_app.command("run")
def train_run(
    experiment: Annotated[str, typer.Argument(help="Experiment name to run.")],
    python: Annotated[
        str, typer.Option("--python", help="Python interpreter to use.")
    ] = _default_python(),
    only_stage: Annotated[
        list[str] | None,
        typer.Option("--only-stage", help="Run only selected stage names."),
    ] = None,
    skip_validate: Annotated[bool, typer.Option("--skip-validate")] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
) -> None:
    loaded_experiment = load_experiment(experiment)
    if not skip_validate:
        _report_validation_failures(list(loaded_experiment.train_datasets))

    selected_stage_names = set(only_stage or [])
    stages = [
        stage
        for stage in loaded_experiment.train_stages
        if not selected_stage_names or stage.name in selected_stage_names
    ]
    if not stages:
        typer.echo(
            f"No train stages selected for experiment {loaded_experiment.name}",
            err=True,
        )
        raise typer.Exit(code=1)

    for stage in stages:
        typer.echo(
            f"==> {loaded_experiment.name}:{stage.name} [{stage.runner}] --yaml={stage.config}"
        )
        run_stage(stage, python_bin=python, dry_run=dry_run)


@eval_app.command("list")
def eval_list() -> None:
    for experiment in list_experiments():
        if experiment.eval_stage is None:
            continue
        typer.echo(
            f"{experiment.name}: {experiment.eval_stage.name} -> {experiment.eval_stage.config}"
        )


@eval_app.command("run")
def eval_run(
    experiment: Annotated[str, typer.Argument(help="Experiment name to evaluate.")],
    python: Annotated[
        str, typer.Option("--python", help="Python interpreter to use.")
    ] = _default_python(),
    skip_validate: Annotated[bool, typer.Option("--skip-validate")] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
) -> None:
    loaded_experiment = load_experiment(experiment)
    if loaded_experiment.eval_stage is None:
        typer.echo(
            f"Experiment {loaded_experiment.name} does not define an evaluation stage",
            err=True,
        )
        raise typer.Exit(code=1)

    if not skip_validate:
        _report_validation_failures(list(loaded_experiment.eval_datasets))

    stage = loaded_experiment.eval_stage
    typer.echo(
        f"==> {loaded_experiment.name}:{stage.name} [{stage.runner}] --yaml={stage.config}"
    )
    run_stage(stage, python_bin=python, dry_run=dry_run)


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    try:
        app(args=args, prog_name="craftlab", standalone_mode=False)
    except typer.Exit as exc:
        return int(exc.exit_code)
    return 0
