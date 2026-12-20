"""`mcplatch init`, `--env-file` and friendly command-line errors."""

from __future__ import annotations

import os
import stat
import tomllib
from pathlib import Path

import pytest

import mcplatch
from mcplatch.cli import main
from mcplatch.config import EdgeSettings


@pytest.fixture(autouse=True)
def clean(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A private copy of the environment, so settings loaded from a file never leak into other tests.
    monkeypatch.setattr(os, "environ", os.environ.copy())
    for name in [n for n in os.environ if n.startswith("MCPLATCH_")]:
        del os.environ[name]
    monkeypatch.chdir(tmp_path)


def run(*argv: str) -> int:
    with pytest.raises(SystemExit) as stopped:
        main(list(argv))
    return int(stopped.value.code or 0)


def serve(monkeypatch: pytest.MonkeyPatch, *extra: str) -> tuple[int, bool]:
    import uvicorn

    started: list[bool] = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: started.append(True))
    return run("serve", "--mock", *extra), bool(started)


def values() -> dict[str, str]:
    lines = [ln for ln in Path(".env").read_text().splitlines() if ln and not ln.startswith("#")]
    return dict(ln.split("=", 1) for ln in lines)


def test_init_creates_private_unique_keys_without_printing_them(capsys: pytest.CaptureFixture[str]) -> None:
    assert run("init") == 0
    keys = [values()[f"MCPLATCH_{n}"] for n in ("API_KEY", "APPROVER_KEY", "APPROVAL_SECRET", "SIGNING_KEY")]
    assert len(set(keys)) == 4 and all(len(k) == 64 for k in keys)
    if os.name == "posix":
        assert stat.S_IMODE(Path(".env").stat().st_mode) == 0o600
    shown = capsys.readouterr()
    assert not any(k in shown.out + shown.err for k in keys)


def test_init_never_changes_an_existing_file() -> None:
    Path(".env").write_text("mine")
    assert run("init") == 0
    assert Path(".env").read_text() == "mine"


def test_init_does_not_write_through_a_symlink() -> None:
    Path(".env").symlink_to("elsewhere")
    run("init")
    assert not Path("elsewhere").exists()


def test_serve_starts_with_the_file_init_creates(monkeypatch: pytest.MonkeyPatch) -> None:
    run("init")
    assert serve(monkeypatch, "--env-file", ".env") == (0, True)
    settings = EdgeSettings.from_env()
    assert settings.api_key == values()["MCPLATCH_API_KEY"] and settings.signing_key


def test_env_file_is_never_loaded_unless_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    run("init")
    assert serve(monkeypatch) == (1, False)


def test_existing_variables_win_and_other_names_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    run("init")
    with Path(".env").open("a") as handle:
        handle.write("PATH=/nowhere\nexport MCPLATCH_KEY_ID=\"k9\"\n")
    os.environ["MCPLATCH_API_KEY"] = "from-the-environment-0123456789abcdef"
    path = os.environ["PATH"]
    assert serve(monkeypatch, "--env-file", ".env") == (0, True)
    assert os.environ["MCPLATCH_API_KEY"] == "from-the-environment-0123456789abcdef"
    assert os.environ["PATH"] == path and os.environ["MCPLATCH_KEY_ID"] == "k9"


def test_strict_signing_in_the_settings_is_respected(monkeypatch: pytest.MonkeyPatch) -> None:
    run("init")
    text = Path(".env").read_text().replace(values()["MCPLATCH_SIGNING_KEY"], "")
    Path(".env").write_text(text)
    assert serve(monkeypatch, "--env-file", ".env") == (1, False)


@pytest.mark.parametrize("argv", [("serve",), ("serve", "--env-file", "missing.env"), ("verify-ledger", "--ledger", "x")])
def test_setup_problems_are_explained_without_a_traceback(argv: tuple[str, ...], capsys: pytest.CaptureFixture[str]) -> None:
    assert run(*argv) == 1
    assert capsys.readouterr().err.startswith("Error: ")


def test_bad_line_is_reported_without_showing_its_text(capsys: pytest.CaptureFixture[str]) -> None:
    Path(".env").write_text("supersecretvalue\n")
    assert run("serve", "--env-file", ".env") == 1
    shown = capsys.readouterr().err
    assert "line 1" in shown and "supersecretvalue" not in shown


def test_version_matches_the_package(capsys: pytest.CaptureFixture[str]) -> None:
    project = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text())
    assert run("--version") == 0
    assert capsys.readouterr().out.strip() == f"mcplatch {mcplatch.__version__}"
    assert project["project"]["version"] == mcplatch.__version__
