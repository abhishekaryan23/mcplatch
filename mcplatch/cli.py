"""CLI entrypoint for MCPLatch (`init`, `serve`, `seal`, `verify-ledger`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mcplatch import __version__
from mcplatch.config import ConfigurationError, EdgeSettings
from mcplatch.contracts import LedgerIntegrityError, OutcomeCase
from mcplatch.envfile import create_env_file, load_env_file
from mcplatch.policy import EdgePolicyEngine, ledger_head_path
from mcplatch.qualification import seal_outcome_suite
from mcplatch.sidecar import create_sidecar_app


def _cmd_init(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if create_env_file(path):
        print(f"Created {path} with new private keys. Don't share it or commit it to Git.")
    else:
        print(f"Keeping your existing {path} file.")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    settings = EdgeSettings.from_env(strict_signing=args.strict_signing or None)
    if not args.insecure_dev:
        if not settings.api_key or not settings.all_approver_keys():
            raise ConfigurationError(
                "Refusing to start without BOTH MCPLATCH_API_KEY and an approver key "
                "(MCPLATCH_APPROVER_KEY or MCPLATCH_APPROVER_KEYS). Run `mcplatch init`, then "
                "`mcplatch serve --env-file .env`. Pass --insecure-dev only for local testing."
            )
    app = create_sidecar_app(settings, mock_mode=args.mock)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def _cmd_seal(args: argparse.Namespace) -> int:
    settings = EdgeSettings.from_env(strict_signing=True)
    assert settings.signing_key is not None
    raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
    cases = [
        OutcomeCase(
            case_id=str(c["case_id"]),
            prompt=str(c["prompt"]),
            expected_verdict=c["expected_verdict"],
            expected_tool=c.get("expected_tool"),
            expected_args=c.get("expected_args"),
            category=str(c.get("category", "standard")),
        )
        for c in raw["cases"]
    ]
    out = seal_outcome_suite(str(raw["suite_id"]), cases, Path(args.output), signing_key=settings.signing_key)
    print(f"Sealed {len(cases)} outcome cases -> {out} (mode 0o444)")
    return 0


def _cmd_verify_ledger(args: argparse.Namespace) -> int:
    settings = EdgeSettings.from_env(strict_signing=True)
    policy = EdgePolicyEngine(settings)
    ledger = Path(args.ledger)
    if not ledger.exists():
        print(f"Ledger not found: {ledger}", file=sys.stderr)
        return 1
    ok, errors = policy.verify_ledger_file(ledger)
    for err in errors:
        print(err, file=sys.stderr)
    count = 0
    if ledger.is_file():
        count = sum(1 for ln in ledger.read_text(encoding="utf-8").splitlines() if ln.strip())
    print(f"Hash-chain + HMAC + signed-head verification: {'VALID' if ok else 'FAILED'} ({count} receipts).")
    return 0 if ok else 2


def _cmd_init_ledger_head(args: argparse.Namespace) -> int:
    settings = EdgeSettings.from_env(strict_signing=True)
    policy = EdgePolicyEngine(settings)
    ledger = Path(args.ledger)
    try:
        head = policy.init_ledger_head(ledger)
    except LedgerIntegrityError as exc:
        print(f"Failed to initialize signed ledger head: {exc}", file=sys.stderr)
        return 2
    print(f"Initialized signed head at seq={head['seq']} -> {ledger_head_path(ledger)}")
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mcplatch", description="MCPLatch Edge Governance Sidecar")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    env_file = argparse.ArgumentParser(add_help=False)
    env_file.add_argument("--env-file", metavar="FILE", help="Load MCPLATCH_* settings from this file")

    p_setup = sub.add_parser("init", help="Create a private settings file with new random keys")
    p_setup.add_argument("--path", default=".env", help="Where to create it (default: .env)")
    p_setup.set_defaults(func=_cmd_init)

    p_serve = sub.add_parser("serve", parents=[env_file], help="Run the fail-closed HTTP governance sidecar")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8780)
    p_serve.add_argument("--mock", action="store_true", help="Run deterministic in-memory mock backend")
    p_serve.add_argument("--strict-signing", action="store_true", help="Require MCPLATCH_SIGNING_KEY at startup")
    p_serve.add_argument(
        "--insecure-dev",
        action="store_true",
        help="Allow starting without API/approver keys for local development only",
    )
    p_serve.set_defaults(func=_cmd_serve)

    p_seal = sub.add_parser("seal", parents=[env_file], help="Seal an outcome test suite with SHA-256 + HMAC-SHA256 + chmod 0o444")
    p_seal.add_argument("--input", required=True)
    p_seal.add_argument("--output", required=True)
    p_seal.set_defaults(func=_cmd_seal)

    p_ver = sub.add_parser(
        "verify-ledger",
        parents=[env_file],
        help="Verify HMAC signatures, hash-chain, and signed head of a JSONL ledger",
    )
    p_ver.add_argument("--ledger", required=True)
    p_ver.set_defaults(func=_cmd_verify_ledger)

    p_init = sub.add_parser(
        "init-ledger-head",
        parents=[env_file],
        help="Explicit one-time command to create a signed head file for a valid pre-existing ledger",
    )
    p_init.add_argument("--ledger", required=True)
    p_init.set_defaults(func=_cmd_init_ledger_head)

    args = parser.parse_args(argv)
    try:
        if getattr(args, "env_file", None):
            load_env_file(Path(args.env_file))
        code = args.func(args)
    except ConfigurationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        code = 1
    raise SystemExit(code)


if __name__ == "__main__":
    main()
