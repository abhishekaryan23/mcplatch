"""Immutable accuracy contract, round 2 (issue IDs refer to docs/accuracy_plan_round2.md).

DO NOT EDIT, SKIP OR XFAIL. Fix the product code, not this file. If a test looks wrong,
stop and ask the repo owner. Run `python scripts/verify_accuracy_round2.py` to check integrity.

`test_b<n>_...` contains cases that fail on the first accuracy fix and must pass.
`test_control_...` passes already and must keep passing.
"""

from __future__ import annotations

import random
from typing import Any

import pytest

from mcplatch.contracts import ToolDefinition
from mcplatch.grounding import verify_tool_call_grounded

TEXT: dict[str, Any] = {"type": "string"}
NUMBER: dict[str, Any] = {"type": "number"}


def _accepted(request_text: str, value: Any) -> bool:
    rule = TEXT if isinstance(value, str) else NUMBER
    schema = {"type": "object", "properties": {"item": rule}}
    tool = ToolDefinition(name="run_job", description="Run a job", json_schema=schema)
    return verify_tool_call_grounded(request_text, tool, {"item": value}, allow_empty_asset_registry=True).passed


# --- B1: an action or exclusion joined to a link ---------------------------------------------


@pytest.mark.parametrize("request_text", [
    "Open https://a.example.com;stop node-1",
    "Open https://a.example.com/x;delete node-1",
    "Open https://a.example.com|stop node-1",
    "Open https://a.example.com)stop node-1",
    "Open https://a.example.com/status;restart node-1 now",
])
def test_b1_second_action_joined_to_a_link_is_refused(request_text: str) -> None:
    assert _accepted(request_text, "node-1") is False


@pytest.mark.parametrize("request_text", [
    "Read https://a.example.com;not node-1",
    "Read https://a.example.com/x;except node-1",
    "Read https://a.example.com|never node-1",
    "Read https://a.example.com;don't touch node-2, node-1",
])
def test_b1_exclusion_joined_to_a_link_is_kept(request_text: str) -> None:
    assert _accepted(request_text, "node-1") is False


@pytest.mark.parametrize("link", [
    "https://a.example.com/stop/not/delete", "https://a.example.com/x?stop=1&mode=not", "https://a.example.com/a;v=2/b",
])
def test_control_b1_link_is_still_one_whole_name(link: str) -> None:
    assert _accepted(f"Open {link}", link) is True
    assert _accepted(f"Open {link}", "https://a.example.com") is False


def test_b1_random_second_actions_after_a_link() -> None:
    rng = random.Random()
    for _ in range(200):
        host, node = f"h{rng.randint(10, 99)}.example.org", f"node-{rng.randint(100, 999)}"
        joined = rng.choice(";|)") + rng.choice(("stop", "delete", "Restart", "not", "never", "except"))
        text = f"Open https://{host}/{rng.choice(('', 'x', 'a/b'))}{joined} {node}"
        assert _accepted(text, node) is False, text


# --- B2: numbers with a unit attached ----------------------------------------------------------


@pytest.mark.parametrize(("request_text", "value"), [
    ("Set the timeout to 30s", 30), ("Keep logs for 7d", 7), ("Wait 5m", 5), ("Run for 2h", 2), ("Wait 10mins", 10),
    ("Wait 2hours", 2), ("Grow the disk to 50G", 50), ("Give it 512Mi", 512), ("Give it 4Gi", 4), ("Limit the CPU to 250m", 250),
    ("Cool to 18C", 18), ("Cool to 18.5C", 18.5), ("Heat to 70F, then hold", 70), ("Feed 230V", 230),
    ("Fuse 16A", 16), ("Use 40W", 40), ("Pay 20USD", 20), ("Open at 10am", 10), ("Scale to 3pods", 3), ("Limit to 10/min", 10),
    ("Use ~5 nodes", 5), ("Run it with replicas=5", 5), ("Set x=5,y=6", 6),
])
def test_b2_number_with_a_unit_is_accepted(request_text: str, value: float) -> None:
    assert _accepted(request_text, value) is True


@pytest.mark.parametrize(("request_text", "value"), [
    ("Set it to 8 k", 8), ("Add two dozen", 2), ("Add three dozen", 3), ("Add two and a half cups", 2), ("Add four and a quarter cups", 4),
])
def test_b2_part_of_a_bigger_number_is_refused(request_text: str, value: float) -> None:
    assert _accepted(request_text, value) is False


@pytest.mark.parametrize(("request_text", "value"), [
    ("Set it to 8k", 8), ("Pay $5k", 5), ("Pay $5m", 5), ("Pay $3bn", 3), ("Pay $2.5M", 2.5), ("Set it to 2e5", 2), ("Set it to 0x10", 0),
    ("Show commit 3f9a2", 3), ("Show commit 7d41c", 7), ("Set it to 3/4", 3), ("Restart 4b1.example.com", 4), ("Set it to 15s", 5),
])
def test_control_b2_wrong_number_is_refused(request_text: str, value: float) -> None:
    assert _accepted(request_text, value) is False


# --- B3: names next to ordinary punctuation -----------------------------------------------------


@pytest.mark.parametrize(("request_text", "value"), [
    ("Lock Ann's laptop", "Ann"), ("Check db01.example.com's disk", "db01.example.com"), ("Check web-01's disk", "web-01"),
    ("Restart **web-01**", "web-01"), ("Restart *web-01* now", "web-01"), ("Restart **db01.example.com**", "db01.example.com"),
    ("Ask @ann about it", "ann"), ("Post in #ops today", "ops"), ("Restart host=db01.example.com", "db01.example.com"),
    ("Restart name:web-01", "web-01"), ("Restart host=web-01, please", "web-01"), ("Restart web-01\u2014it is stuck", "web-01"),
    ("Send 'daily report','weekly'", "weekly"),
])
def test_b3_name_next_to_punctuation_is_accepted(request_text: str, value: str) -> None:
    assert _accepted(request_text, value) is True


@pytest.mark.parametrize(("request_text", "value"), [
    ("Check ann@example.com's mailbox", "ann"), ("Check ann@example.com's mailbox", "example.com"), ("Check web-01's disk", "web"),
    ("Restart **web-01**", "web"), ("Restart **db01.example.com**", "example.com"), ("Restart host=db01.example.com", "example.com"),
    ("Restart host=db01.example.com", "db01"), ("Delete path=/data/prod/tmp", "/data/prod"), ("Restart name:web-01", "web"),
    ("Lock the laptops but not Ann's, Bob's", "Bob"), ("Restart host=web-01, not host=web-02, host=web-03", "web-03"),
    ("Restart web-01 but not **web-02**, **web-03**", "web-03"), ("Ask @ann, not @bob or @joe", "joe"),
    ("Restart web-01 and leave Ann's, Bob's alone", "Bob"),
])
def test_control_b3_part_or_excluded_name_is_refused(request_text: str, value: str) -> None:
    assert _accepted(request_text, value) is False


def test_b3_random_names_next_to_punctuation() -> None:
    rng = random.Random()
    for _ in range(200):
        name = rng.choice((f"srv-{rng.randint(10, 99)}", f"q{rng.randint(10, 99)}.example.org"))
        other = f"srv-{rng.randint(100, 999)}"
        before, after = rng.choice((("", "'s disk"), ("**", "**"), ("host=", ""), ("name:", ""), ("*", "*"), ("", "\u2014now")))
        assert _accepted(f"Check {before}{name}{after}", name) is True, (before, name, after)
        assert _accepted(f"Check {other}, not {before}{name}{after}", name) is False, (before, name, after)
