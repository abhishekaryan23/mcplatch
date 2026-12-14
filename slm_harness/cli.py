"""CLI entrypoint for SLM-Harness 3.0 (`serve`, `seal`, `verify-ledger`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from slm_harness.config import EdgeSettings
from slm_harness.contracts import OutcomeCase
from slm_harness.policy import EdgePolicyEngine
from slm_harness.qualification import seal_outcome_suite
from slm_harness.sidecar import create_sidecar_app


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    settings = EdgeSettings.from_env(strict_signing=args.strict_signing)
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
    total = 0
    invalid = 0
    for idx, line in enumerate(ledger.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        total += 1
        rcpt = json.loads(line)
        if not policy.verify_receipt(rcpt):
            invalid += 1
            print(f"INVALID signature at line {idx} ({rcpt.get('receipt_id')})", file=sys.stderr)
    print(f"Verified {total - invalid}/{total} receipts.")
    return 0 if invalid == 0 else 2


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="slm-harness", description="SLM-Harness 3.0 Edge Governance Sidecar")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Run the fail-closed HTTP governance sidecar")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8780)
    p_serve.add_argument("--mock", action="store_true", help="Run deterministic in-memory mock backend")
    p_serve.add_argument("--strict-signing", action="store_true", help="Require SLM_HARNESS_SIGNING_KEY at startup")
    p_serve.set_defaults(func=_cmd_serve)

    p_seal = sub.add_parser("seal", help="Seal an outcome test suite with SHA-256 + HMAC-SHA256 + chmod 0o444")
    p_seal.add_argument("--input", required=True)
    p_seal.add_argument("--output", required=True)
    p_seal.set_defaults(func=_cmd_seal)

    p_ver = sub.add_parser("verify-ledger", help="Verify every HMAC-SHA256 receipt in a WORM JSONL ledger")
    p_ver.add_argument("--ledger", required=True)
    p_ver.set_defaults(func=_cmd_verify_ledger)

    args = parser.parse_args(argv)
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
