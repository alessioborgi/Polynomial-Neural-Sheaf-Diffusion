"""CLI input and environment precedence checks; no training dependencies needed."""
import pytest

from exp.parser import get_parser


@pytest.mark.parametrize("value", ["true", "TRUE", "yes", "y", "on", "t", "1"])
def test_true_values(value):
    assert get_parser().parse_args(["--normalised", value]).normalised is True


@pytest.mark.parametrize("value", ["false", "FALSE", "no", "n", "off", "f", "0"])
def test_false_values(value):
    assert get_parser().parse_args(["--normalised", value]).normalised is False


def test_invalid_boolean_reports_cli_error(capsys):
    with pytest.raises(SystemExit) as exc:
        get_parser().parse_args(["--normalised", "perhaps"])
    assert exc.value.code == 2
    assert "Expected a boolean value" in capsys.readouterr().err


def test_wandb_environment_and_explicit_override(monkeypatch):
    monkeypatch.setenv("WANDB_ENTITY", "team")
    monkeypatch.setenv("ENTITY", "legacy-team")
    monkeypatch.setenv("WANDB_PROJECT", "research")
    args = get_parser().parse_args([])
    assert (args.entity, args.wandb_project) == ("team", "research")
    args = get_parser().parse_args(["--entity", "other", "--wandb_project", "experiment"])
    assert (args.entity, args.wandb_project) == ("other", "experiment")
    monkeypatch.delenv("WANDB_ENTITY")
    assert get_parser().parse_args([]).entity == "legacy-team"
