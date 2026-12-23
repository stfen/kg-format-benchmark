from pathlib import Path

import pytest

from kg_format_benchmark.analysis.noise import BEGIN_MARKER, END_MARKER
from kg_format_benchmark.benchmarks import DEFAULT_BENCHMARKS, BenchmarkName
from kg_format_benchmark.cli import build_parser
from kg_format_benchmark.cli import commands as commands_module
from kg_format_benchmark.cli import parser as parser_module
from kg_format_benchmark.cli.commands import (
    aliases_command,
    merge_command,
    noise_audit_command,
    run_command,
    show_command,
    slices_command,
    status_command,
    summarize_command,
)
from kg_format_benchmark.main import main
from kg_format_benchmark.pipeline.schedule import Shard


def parse(*arguments):
    return build_parser().parse_args(arguments)


def test_slices_defaults():
    args = parse("slices")
    assert args.handler is slices_command
    assert (args.num_questions, args.question_seed, args.keep_question_ids, args.data_dir) == (100, 0, False, Path("data"))
    assert args.benchmarks == list(DEFAULT_BENCHMARKS)
    assert BenchmarkName.LATAMQA_CINE not in args.benchmarks  # multiple choice: only when named


def test_aliases():
    args = parse("aliases", "--benchmarks", "ChronoQG")
    assert (args.handler, args.benchmarks, args.aliases_dir) == (aliases_command, [BenchmarkName.CHRONOQG], Path("data/aliases"))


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


def test_run_session_options():
    args = parse(
        "run", "configs/pilot.yaml", "--run-dir", "runs/campaign", "--models", "qwen2b", "gemma2b-think", "--shard", "2/3"
    )
    assert (args.run_dir, args.models, args.shard) == (Path("runs/campaign"), ["qwen2b", "gemma2b-think"], Shard(2, 3))
    args = parse("run", "configs/pilot.yaml", "--until", "07:30", "--max-hours", "9.5")
    assert (args.until, args.max_hours, args.run_dir, args.models, args.shard) == ("07:30", 9.5, None, None, None)


@pytest.mark.parametrize("option", [("--shard", "3/2"), ("--shard", "half"), ("--until", "7.30"), ("--until", "25:00")])
def test_run_rejects_bad_session_options(option):
    with pytest.raises(SystemExit):
        parse("run", "configs/pilot.yaml", *option)


def test_run_refuses_run_dir_on_resume():
    with pytest.raises(SystemExit, match="--run-dir with a CONFIG"):
        run_command(parse("run", "--resume", "runs/x", "--run-dir", "runs/y"))


def test_status_and_merge():
    args = parse("status", "runs/x")
    assert (args.handler, args.run_dir) == (status_command, Path("runs/x"))
    args = parse("merge", "runs/merged", "copies/a", "copies/b")
    assert (args.handler, args.out, args.run_dirs) == (merge_command, Path("runs/merged"), [Path("copies/a"), Path("copies/b")])


def test_summarize_and_show():
    assert parse("summarize", "runs/x").handler is summarize_command
    args = parse("show", "runs/x", "--question", "hpqa-790", "--prompts")
    assert (args.handler, args.question, args.prompts) == (show_command, "hpqa-790", True)


def test_noise_audit_defaults():
    args = parse("noise-audit")
    assert args.handler is noise_audit_command
    assert (args.data_dir, args.doc, args.tokenizer) == (Path("data"), Path("docs/noise-audit.md"), "Qwen/Qwen3.5-0.8B")


def test_noise_audit_rewrites_only_the_generated_block(tmp_path, monkeypatch):
    monkeypatch.setattr(commands_module, "reference_token_counter", lambda model_name: len)
    monkeypatch.setattr(commands_module, "run_audit", lambda data_dir, count_tokens, tokenizer: f"tables by {tokenizer}")
    doc = tmp_path / "audit.md"
    doc.write_text(f"intro\n{BEGIN_MARKER}\nold\n{END_MARKER}\n", encoding="utf-8")
    noise_audit_command(parse("noise-audit", "--doc", str(doc), "--tokenizer", "tok"))
    assert doc.read_text(encoding="utf-8") == f"intro\n{BEGIN_MARKER}\n\ntables by tok\n\n{END_MARKER}\n"


def test_noise_audit_stops_before_measuring_when_the_doc_has_no_markers(tmp_path, monkeypatch):
    monkeypatch.setattr(commands_module, "run_audit", lambda *arguments: pytest.fail("measured anyway"))
    doc = tmp_path / "audit.md"
    doc.write_text("no markers", encoding="utf-8")
    with pytest.raises(SystemExit, match="has no"):
        noise_audit_command(parse("noise-audit", "--doc", str(doc)))


def test_main_dispatches_to_the_handler(monkeypatch):
    called = []
    monkeypatch.setattr(parser_module, "summarize_command", called.append)
    main(["summarize", "runs/x"])
    assert called[0].run_dir == Path("runs/x")
