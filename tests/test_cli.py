from pathlib import Path

import pytest

from kg_format_benchmark.benchmarks import DEFAULT_BENCHMARKS, BenchmarkName
from kg_format_benchmark.cli import build_parser
from kg_format_benchmark.cli import parser as parser_module
from kg_format_benchmark.cli.commands import (
    aliases_command,
    run_command,
    show_command,
    slices_command,
    summarize_command,
    train_kge_command,
)
from kg_format_benchmark.main import main


def parse(*arguments):
    return build_parser().parse_args(arguments)


def test_slices_defaults():
    args = parse("slices")
    assert args.handler is slices_command
    assert (args.split, args.num_questions, args.seed, args.data_dir) == ("eval", 100, 0, Path("data"))
    assert args.benchmarks == list(DEFAULT_BENCHMARKS)
    assert BenchmarkName.LATAMQA_CINE not in args.benchmarks  # multiple choice: only when named


def test_slices_training_split():
    assert parse("slices", "--split", "train", "--num-questions", "300").split == "train"


def test_aliases_and_train_kge():
    args = parse("aliases", "--benchmarks", "ChronoQG")
    assert (args.handler, args.benchmarks, args.aliases_dir) == (
        aliases_command, [BenchmarkName.CHRONOQG], Path("data/aliases")
    )
    args = parse("train-kge", "configs/kge.yaml", "--retrain")
    assert (args.handler, args.config, args.retrain) == (train_kge_command, Path("configs/kge.yaml"), True)


def test_slices_selected_benchmarks():
    assert parse("slices", "--benchmarks", "HiddenPathQA").benchmarks == [BenchmarkName.HIDDEN_PATH_QA]


def test_run_with_config_and_limit():
    args = parse("run", "configs/pilot.yaml", "--limit", "5")
    assert args.handler is run_command
    assert (args.config, args.resume, args.limit) == (Path("configs/pilot.yaml"), None, 5)


def test_run_resume():
    args = parse("run", "--resume", "runs/x")
    assert (args.config, args.resume) == (None, Path("runs/x"))


@pytest.mark.parametrize("arguments", [("run",), ("run", "configs/pilot.yaml", "--resume", "runs/x")])
def test_run_needs_exactly_one_of_config_and_resume(arguments):
    with pytest.raises(SystemExit):
        parse(*arguments)


def test_run_refuses_limit_on_resume():
    with pytest.raises(SystemExit, match="--limit cannot change"):
        run_command(parse("run", "--resume", "runs/x", "--limit", "5"))


def test_summarize_and_show():
    assert parse("summarize", "runs/x").handler is summarize_command
    args = parse("show", "runs/x", "--question", "hpqa-790", "--prompts")
    assert (args.handler, args.question, args.prompts) == (show_command, "hpqa-790", True)


def test_main_dispatches_to_the_handler(monkeypatch):
    called = []
    monkeypatch.setattr(parser_module, "summarize_command", called.append)
    main(["summarize", "runs/x"])
    assert called[0].run_dir == Path("runs/x")
