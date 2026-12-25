"""Tests for the command-line interface."""

import pytest

from nanoinfer.cli import main, parse_args


def test_defaults():
    args = parse_args(["hello"])
    assert args.prompt == "hello"
    assert args.max_new_tokens == 50
    assert args.temperature == 0.0
    assert args.top_k is None and args.top_p is None and args.seed is None
    assert args.device == "auto"


def test_short_options():
    args = parse_args(
        [
            "hi",
            "-n",
            "10",
            "-t",
            "0.8",
            "-k",
            "40",
            "--top-p",
            "0.9",
            "-s",
            "1",
            "-d",
            "cpu",
        ]
    )
    assert (
        args.max_new_tokens,
        args.temperature,
        args.top_k,
        args.top_p,
        args.seed,
        args.device,
    ) == (10, 0.8, 40, 0.9, 1, "cpu")


def test_top_p_without_temperature_is_rejected():
    with pytest.raises(SystemExit):
        parse_args(["hi", "--top-p", "0.9"])


def test_prompt_is_required():
    with pytest.raises(SystemExit):
        parse_args([])


@pytest.mark.slow
def test_cli_generates_text(capsys):
    main(["The cat sat on the", "-n", "5", "-d", "cpu"])
    printed = capsys.readouterr().out
    assert printed.startswith("The cat sat on the")


def test_model_flag():
    assert parse_args(["hi"]).model == "gpt2"
    args = parse_args(["-m", "qwen3", "hi"])
    assert (args.model, args.prompt, args.think) == ("qwen3", "hi", False)


def test_qwen3_without_prompt_means_chat():
    assert parse_args(["--model", "qwen3"]).prompt is None


def test_think_is_qwen3_only():
    with pytest.raises(SystemExit):
        parse_args(["hi", "--think"])


@pytest.mark.slow
def test_cli_qwen3_answers(capsys):
    main(["-m", "qwen3", "What is the capital of France?", "-n", "20", "-d", "cpu"])
    assert "Paris" in capsys.readouterr().out


@pytest.mark.slow
def test_cli_qwen3_chat_remembers(capsys, monkeypatch):
    """Turn 2 can only be answered from turn 1, so the history must be sent."""
    lines = iter(
        ["Remember this number: 7319.", "What number did I ask you to remember?", ""]
    )
    monkeypatch.setattr("builtins.input", lambda _: next(lines))
    main(["-m", "qwen3", "-n", "40", "-d", "cpu"])
    out = capsys.readouterr().out
    assert out.count("qwen>") == 2
    assert "7319" in out.split("qwen>")[-1]
