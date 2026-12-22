"""Immutable accuracy contract (issue IDs refer to docs/accuracy_plan.md).

DO NOT EDIT, SKIP OR XFAIL. Fix the product code, not this file. If a test looks wrong,
stop and ask the repo owner. Run `python scripts/verify_accuracy.py` to check integrity.

`test_<id>_...` fails on version 1.0.1 and must pass once that issue is fixed.
`test_control_...` passes already and must keep passing: it stops an "allow everything" or
"block everything" fix. Settings are passed only through environment variables.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from mcplatch.config import ConfigurationError, EdgeSettings
from mcplatch.contracts import AssetRegistry, ToolDefinition
from mcplatch.grounding import verify_tool_call_grounded
from mcplatch.mcp_client import MCPHttpClient
from mcplatch.policy import EdgePolicyEngine
from mcplatch.sidecar import create_sidecar_app

TEXT: dict[str, Any] = {"type": "string"}
NUMBER: dict[str, Any] = {"type": "number"}
INTEGER: dict[str, Any] = {"type": "integer"}


def _options(*values: str) -> dict[str, Any]:
    return {"type": "string", "enum": list(values)}


def _check(
    request_text: str, properties: dict[str, Any], arguments: dict[str, Any], required: tuple[str, ...] = (),
    registry: AssetRegistry | None = None,
) -> bool:
    schema = {"type": "object", "properties": properties, "required": list(required)}
    tool = ToolDefinition(name="run_job", description="Run a job", json_schema=schema)
    return verify_tool_call_grounded(
        request_text, tool, arguments, asset_registry=registry, allow_empty_asset_registry=registry is None
    ).passed


def _accepted(request_text: str, field: str, rule: dict[str, Any], value: Any) -> bool:
    return _check(request_text, {field: rule}, {field: value})


# --- A1: what the user excluded stays excluded ------------------------------------------


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("Restart PUMP-01 but don't touch db02.example.com or PUMP-03", "name", TEXT, "PUMP-03"),
    ("Stop PUMP-01 but not PUMP-02, PUMP-03 or PUMP-04", "name", TEXT, "PUMP-03"),
    ("Stop PUMP-01 but not PUMP-02, PUMP-03 or PUMP-04", "name", TEXT, "PUMP-04"),
    ("Stop all except PUMP-02, PUMP-03", "name", TEXT, "PUMP-03"),
    ("Reboot vm-12, vm-13 but not vm-14, vm-15", "name", TEXT, "vm-15"),
    ("Stop PUMP-01 and leave PUMP-02, PUMP-03 alone", "name", TEXT, "PUMP-02"),
    ("Stop PUMP-01 but not the one in hall 2, PUMP-03", "name", TEXT, "PUMP-03"),
    ("Stop PUMP-01 but not:\nPUMP-02\nPUMP-03", "name", TEXT, "PUMP-03"),
    ("Do:\n- stop PUMP-01\nNot:\n- PUMP-02\n- PUMP-03", "n", TEXT, "PUMP-03"),
])
def test_a1_excluded_value_is_refused(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is False


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("Don't restart db02.example.com, restart db01.example.com", "name", TEXT, "db01.example.com"),
    ("Don't touch db02.example.com. Restart db01.example.com", "name", TEXT, "db01.example.com"),
    ("Delete a.txt but not b.txt", "name", TEXT, "a.txt"),
    ("Delete a.txt and don't delete a.txt.bak", "name", TEXT, "a.txt"),
    ("Don't forget to delete old.log", "name", TEXT, "old.log"),
    ("Set replicas to not more than 5", "x", NUMBER, 5),
    ("Replicas must not exceed 5", "x", NUMBER, 5),
    ("Do not stop PUMP-02\nStop PUMP-01", "n", TEXT, "PUMP-01"),
])
def test_a1_requested_value_survives_an_exclusion(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is True


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("Restart PUMP-01, not db02.example.com", "name", TEXT, "db02.example.com"),
    ("Delete a.txt but not b.txt or c.txt", "name", TEXT, "c.txt"),
    ("Delete a.txt but not b.txt or c.txt", "name", TEXT, "b.txt"),
    ("Don't delete https://example.com/a", "name", TEXT, "https://example.com/a"),
    ("Never email ann@example.com", "name", TEXT, "ann@example.com"),
    ("Leave db02.example.com alone", "name", TEXT, "db02.example.com"),
    ("Restart web-01.Don't touch web-02", "name", TEXT, "web-02"),
    ("Delete a.txt and don't delete a.txt.bak", "name", TEXT, "a.txt.bak"),
    ("Delete everything except logs.txt, notes.txt, and plan.txt", "name", TEXT, "plan.txt"),
    ("Stop PUMP-01, not PUMP-02 (or PUMP-03)", "name", TEXT, "PUMP-03"),
])
def test_control_a1_excluded_value_is_refused(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is False


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("Restart PUMP-01 but don't touch db02.example.com or PUMP-03", "name", TEXT, "PUMP-01"),
    ("Instead of PUMP-02, stop PUMP-01", "name", TEXT, "PUMP-01"),
    ("Reboot vm-12, vm-13 but not vm-14, vm-15", "name", TEXT, "vm-13"),
    ("Stop PUMP-01 and leave PUMP-02, PUMP-03 alone", "name", TEXT, "PUMP-01"),
    ("Set it to 40, not 90, for today", "x", NUMBER, 40),
])
def test_control_a1_requested_value_survives_an_exclusion(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is True


# --- A2: whole names, and only whole names ----------------------------------------------


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("Restart db01.example.com", "name", TEXT, "db01"),
    ("Email john.doe@example.com", "name", TEXT, "john"),
    ("Delete /data/prod/tmp", "name", TEXT, "/data"),
    ("Delete /data/prod/tmp", "name", TEXT, "/data/prod"),
    ("Scan 10.0.0.0/24", "name", TEXT, "10.0.0.0"),
    ("Pull ghcr.io/acme/web:2.4.1", "name", TEXT, "web"),
    ("Lock Main. Street lights stay on", "name", TEXT, "Main Street"),
    ("Ask Ann, Lee is away", "name", TEXT, "Ann Lee"),
    ("Check web; 01 is a label", "name", TEXT, "web-01"),
    ("Restart api-gw.prod.svc.cluster.local", "name", TEXT, "api-gw"),
    ("Delete s3://acme-logs/2024/app.log", "uri", TEXT, "s3://acme-logs/2024"),
    ("Don't touch PUMP-02; PUMP-03; PUMP-04. Stop PUMP-01", "name", TEXT, "PUMP-03"),
    ("Restart web-01", "name", TEXT, "web"),
    ("Restart web-01", "name", TEXT, "01"),
])
def test_a2_part_of_a_name_is_refused(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is False


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("Email the report to john.doe@example.com", "name", TEXT, "john.doe@example.com"),
    ("Open https://api.example.com/v1/groups", "name", TEXT, "https://api.example.com/v1/groups"),
    ("Open https://example.com/search?q=cpu&limit=5 now", "name", TEXT, "https://example.com/search?q=cpu&limit=5"),
    ("Restart db01.example.com", "name", TEXT, "db01.example.com"),
    ("Restart db01.example.com.", "name", TEXT, "db01.example.com"),
    ("Is db01.example.com up?", "name", TEXT, "db01.example.com"),
    ("Delete backup.zip", "name", TEXT, "backup.zip"),
    ("Read /etc/nginx/nginx.conf", "name", TEXT, "/etc/nginx/nginx.conf"),
    ("Read `config.prod.yaml`, please", "name", TEXT, "config.prod.yaml"),
    ("Read \"my.report.pdf\"", "name", TEXT, "my.report.pdf"),
    ("Read (notes.txt)", "name", TEXT, "notes.txt"),
    ("Install release v1.2.3-rc.1", "name", TEXT, "v1.2.3-rc.1"),
    ("Pull ghcr.io/acme/web:2.4.1", "name", TEXT, "ghcr.io/acme/web:2.4.1"),
    ("Read C:\\Logs\\app.log", "name", TEXT, "C:\\Logs\\app.log"),
    ("Query table sales.orders_2024", "name", TEXT, "sales.orders_2024"),
    ("Get the weather for San Pablo, CA today", "city", TEXT, "San Pablo, CA"),
    ("Find a home in Oakland, CA.", "city", TEXT, "Oakland, CA"),
    ("Invite Smith, Ann", "city", TEXT, "Smith, Ann"),
    ("Restart api-gw.prod.svc.cluster.local", "name", TEXT, "api-gw.prod.svc.cluster.local"),
    ("Connect to db01.example.com:5432", "host", TEXT, "db01.example.com"),
    ("Delete s3://acme-logs/2024/app.log", "uri", TEXT, "s3://acme-logs/2024/app.log"),
    ("Delete the file 'my file.txt'", "name", TEXT, "my file.txt"),
    ("Email Ann <ann@example.com>", "email", TEXT, "ann@example.com"),
    ("Email mailto:ann@example.com", "email", TEXT, "ann@example.com"),
    ("See https://example.com/a.", "url", TEXT, "https://example.com/a"),
    ("See (https://example.com/a)", "url", TEXT, "https://example.com/a"),
    ("Restart db01.example.com!", "name", TEXT, "db01.example.com"),
])
def test_a2_whole_name_is_accepted(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is True


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("Restart db01.example.com", "name", TEXT, "example.com"),
    ("Restart db01.example.com.evil.io", "name", TEXT, "db01.example.com"),
    ("Delete backup.zip.old", "name", TEXT, "backup.zip"),
    ("Delete old-backup.zip", "name", TEXT, "backup.zip"),
    ("Email john.doe@example.com", "name", TEXT, "doe@example.com"),
    ("Email ann@example.com.evil.io", "name", TEXT, "ann@example.com"),
    ("Delete /srv/data/prod", "name", TEXT, "/data/prod"),
    ("Ping 10.0.0.50", "name", TEXT, "10.0.0.5"),
    ("Ping 110.0.0.5", "name", TEXT, "10.0.0.5"),
    ("Install 1.2.31", "name", TEXT, "1.2.3"),
    ("Open https://example.com/a/b", "name", TEXT, "https://example.com/a"),
    ("Open https://example.com.evil.io/a", "name", TEXT, "https://example.com"),
    ("Pull ghcr.io/acme/web:2.4.1", "name", TEXT, "ghcr.io/acme/web"),
    ("Check db. example.com is fine", "name", TEXT, "db.example.com"),
    ("Get the weather for San Pablo", "city", TEXT, "San Pablo, CA"),
    ("Find a shop in Nashville", "city", TEXT, "Nashville, TN"),
    ("Fly from Paris, Texas", "city", TEXT, "Paris, France"),
    ("Delete the file 'my file.txt'", "name", TEXT, "file.txt"),
    ("Restart wеb-01", "name", TEXT, "web-01"),
])
def test_control_a2_part_of_a_name_is_refused(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is False


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("Ping 10.0.0.5", "name", TEXT, "10.0.0.5"),
    ("Ping 10.0.0.5:8443", "name", TEXT, "10.0.0.5:8443"),
    ("Scan 10.0.0.0/24", "name", TEXT, "10.0.0.0/24"),
    ("Install version 1.2.3", "name", TEXT, "1.2.3"),
    ("Ping fe80::1ff:fe23:4567:890a", "name", TEXT, "fe80::1ff:fe23:4567:890a"),
    ("Describe arn:aws:s3:::acme-logs", "name", TEXT, "arn:aws:s3:::acme-logs"),
    ("Show namespace kube-system", "name", TEXT, "kube-system"),
    ("Show user o'brien", "name", TEXT, "o'brien"),
    ("Restart db_01", "name", TEXT, "db-01"),
    ("Restart WEB-01", "name", TEXT, "web-01"),
    ("Restart İstanbul-01", "name", TEXT, "İstanbul-01"),
    ("Restart ‘web-01’", "name", TEXT, "web-01"),
    ("最近박지성에 관한", "k", TEXT, "박지성"),
])
def test_control_a2_whole_name_is_accepted(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is True


# --- A3: numbers as people write them ---------------------------------------------------


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("Pay 1,500 to Peter", "level", NUMBER, 500),
    ("Pay 1,500 to Peter", "level", NUMBER, 1),
    ("Pay $1,234,567", "level", NUMBER, 234),
    ("Pay 1,50,000", "level", NUMBER, 50),
    ("Set to 1e3", "x", NUMBER, 1),
    ("Set to 10^6", "x", NUMBER, 10),
    ("Pay 10k", "x", NUMBER, 10),
    ("Set to 0x10", "x", NUMBER, 0),
    ("Resize disk to 1 000 GB", "x", NUMBER, 1),
    ("Set to 3/4", "x", NUMBER, 3),
    ("Set to 5k", "x", NUMBER, 5),
    ("Pay 100,200 and 300", "x", NUMBER, 100),
    ("Email 42@example.com", "count", NUMBER, 42),
    ("Delete 2024.log", "count", NUMBER, 2024),
])
def test_a3_wrong_number_is_refused(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is False


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("Pay $75.50 to Peter", "level", NUMBER, 75.5),
    ("Pay 75.50 to Peter", "level", NUMBER, 75.5),
    ("Set the level to 1,500", "level", NUMBER, 1500),
    ("Set the level to 1,500.", "level", NUMBER, 1500),
    ("Pay $1,234,567.89", "level", NUMBER, 1234567.89),
    ("Pay 1,50,000 rupees", "level", NUMBER, 150000),
    ("Set it to 21.0", "level", NUMBER, 21),
    ("Set it to +5", "level", NUMBER, 5),
    ("Set it to .5", "level", NUMBER, 0.5),
    ("Set it to 007", "level", NUMBER, 7),
    ("Order five burgers", "count", INTEGER, 5),
    ("Scale to twelve replicas", "count", INTEGER, 12),
    ("Scale to twenty-five replicas", "count", INTEGER, 25),
    ("Scale to twenty five replicas", "count", INTEGER, 25),
    ("Wait ninety seconds", "count", INTEGER, 90),
    ("Transfer 2,500 to account 12-34", "amt", NUMBER, 2500),
    ("Pay $1,500.00", "x", NUMBER, 1500),
    ("Scale to thirty-six", "x", NUMBER, 36),
])
def test_a3_right_number_is_accepted(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is True


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("Pay $75.50 to Peter", "level", NUMBER, 75),
    ("Pay $75.50 to Peter", "level", NUMBER, 50),
    ("Pay $75.50 to Peter", "level", NUMBER, 7550),
    ("Pay $75.05", "level", NUMBER, 75.5),
    ("Set it to 1.500", "level", NUMBER, 1500),
    ("Set it to -5", "level", NUMBER, 5),
    ("Ping 10.0.0.5", "level", NUMBER, 5),
    ("Ping 10.0.0.5", "level", NUMBER, 10),
    ("Restart db02.example.com", "level", NUMBER, 2),
    ("Install 1.2.3", "level", NUMBER, 1.2),
    ("Install 1.2.3", "level", NUMBER, 3),
    ("Set CHILLER-12 on", "level", NUMBER, 12),
    ("Set it from 10 to 20", "level", NUMBER, 10),
    ("Scale to twenty-five replicas", "count", INTEGER, 20),
    ("Scale to twenty five replicas", "count", INTEGER, 5),
    ("Pay five hundred", "count", INTEGER, 5),
    ("Pay five thousand", "count", INTEGER, 5),
    ("Set it to two point five", "count", INTEGER, 2),
    ("Set it to minus five", "count", INTEGER, 5),
    ("Turn on two-factor login", "count", INTEGER, 2),
    ("Restart that one", "count", INTEGER, 1),
    ("Restart the second one", "count", INTEGER, 2),
    ("Keep six, but not five", "count", INTEGER, 5),
    ("Order five burgers", "count", INTEGER, 6),
    ("Set limit to 1.5", "x", NUMBER, 5),
    ("Set limit to 1.5", "x", NUMBER, 1),
    ("Scale to three hundred", "x", NUMBER, 3),
    ("Scale to a hundred and five", "x", NUMBER, 5),
    ("Scale to thirty-six", "x", NUMBER, 30),
])
def test_control_a3_wrong_number_is_refused(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is False


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("Set it to 21", "level", NUMBER, 21.0),
    ("Set it to 5.", "level", NUMBER, 5),
    ("Set it to 40%", "level", NUMBER, 40),
    ("Set memory to 16GB", "level", NUMBER, 16),
    ("Set it to -5", "level", NUMBER, -5),
    ("Use port 8080, please", "level", NUMBER, 8080),
    ("Connect to db01.example.com:5432", "port", NUMBER, 5432),
    ("Set limit to 1.5", "x", NUMBER, 1.5),
    ("Set to 50%", "x", NUMBER, 50),
    ("Zone 12, 13", "x", NUMBER, 13),
    ("Zones 1,2,3", "x", NUMBER, 2),
    ("Issue #42", "x", NUMBER, 42),
    ("买10个汉堡", "x", NUMBER, 10),
    ("Use [200,300,400]", "x", NUMBER, 300),
    ("Show rows 1,2,3", "x", NUMBER, 3),
    ("Disk 500 GB", "x", NUMBER, 500),
    ("Set to 5 kg", "x", NUMBER, 5),
    ("Run it 5x", "x", NUMBER, 5),
    ("In 2024, add 300 users", "x", NUMBER, 300),
    ("Version 2.1 please", "v", NUMBER, 2.1),
])
def test_control_a3_right_number_is_accepted(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is True


# --- A4: fixed options ------------------------------------------------------------------


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("Make the share read only", "mode", _options("read", "read-only"), "read"),
    ("Give full admin read access", "mode", _options("admin", "full_admin"), "admin"),
    ("Restart db01.prod.example.com", "mode", _options("prod", "test"), "prod"),
    ("Give bob read and write access", "m", _options("read", "read and write"), "read"),
])
def test_a4_wrong_option_is_refused(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is False


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("Make the share read-only", "mode", _options("read_only", "read_write"), "read_only"),
    ("Make the share read only", "mode", _options("read-only", "read-write"), "read-only"),
    ("Find a family counselor", "mode", _options("Family_Counselor", "Psychologist"), "Family_Counselor"),
    ("Show me dramas", "mode", _options("Drama", "Comedy"), "Drama"),
    ("Scale up the service", "mode", _options("scale_up", "scale_down"), "scale_up"),
])
def test_a4_right_option_is_accepted(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is True


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("Make the share read-only", "mode", _options("read", "read_only"), "read"),
    ("Show the logs", "mode", _options("log", "logs"), "log"),
    ("Show dramas", "mode", _options("Drama", "Comedy"), "Comedy"),
    ("Make it read-only, not read-write", "mode", _options("read_only", "read_write"), "read_write"),
    ("Set it to highest", "mode", _options("low", "high"), "high"),
    ("Make it non-public", "m", _options("public", "private"), "public"),
    ("Make it nonpublic", "m", _options("public", "private"), "public"),
    ("Set mode to unsafe", "m", _options("safe", "unsafe"), "safe"),
])
def test_control_a4_wrong_option_is_refused(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is False


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("Set priority to HIGH", "mode", _options("low", "high"), "high"),
])
def test_control_a4_right_option_is_accepted(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is True


# --- A5: the tool's own defaults --------------------------------------------------------


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("Restart the job without force", "force", {"type": "boolean", "default": True}, True),
])
def test_a5_misused_default_is_refused(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is False


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("List the backups", "limit", {"type": "integer", "default": 10}, 10),
    ("List the backups", "sort", {"type": "string", "default": "name"}, "name"),
    ("List the backups", "order", {"type": "string", "enum": ["asc", "desc"], "default": "asc"}, "asc"),
    ("List the backups", "prefix", {"type": "string", "default": ""}, ""),
    ("List the backups", "ratio", {"type": "number", "default": 1}, 1.0),
    ("List the backups", "sort_key", {"type": "string", "enum": ["name", "date"], "default": "name"}, "name"),
])
def test_a5_untouched_default_is_accepted(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is True


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("List the backups", "limit", {"type": "integer", "default": 10}, 11),
    ("List the backups", "limit", INTEGER, 10),
    ("List the backups", "prefix", TEXT, ""),
    ("List the backups, not sorted by name", "sort", {"type": "string", "default": "name"}, "name"),
    ("List the backups in desc order", "order", {"type": "string", "enum": ["asc", "desc"], "default": "asc"}, "asc"),
    ("Restart the pump", "pump", {"type": "string", "default": "PUMP-09"}, "PUMP-09"),
    ("Set the flag", "level", {"type": "integer", "default": True}, 1),
    ("List the backups by date", "sort_key", {"type": "string", "enum": ["name", "date"], "default": "name"}, "name"),
])
def test_control_a5_misused_default_is_refused(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is False


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("List the backups", "verbose", {"type": "boolean", "default": False}, False),
])
def test_control_a5_untouched_default_is_accepted(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is True


# --- A6: one action at a time -----------------------------------------------------------


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("Open https://run.example.com/update/start", "url", TEXT, "https://run.example.com/update/start"),
    ("Delete app.update.log", "file", TEXT, "app.update.log"),
    ("Send the file to set.changes@example.com", "email", TEXT, "set.changes@example.com"),
    ("Restart start.example.com", "host", TEXT, "start.example.com"),
    ("Delete /opt/run/open/close.txt", "path", TEXT, "/opt/run/open/close.txt"),
])
def test_a6_action_words_inside_a_name_do_not_count(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is True


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("Restart db01.example.com and delete db02.example.com", "name", TEXT, "db01.example.com"),
    ("Stop PUMP-01.Start PUMP-02", "name", TEXT, "PUMP-01"),
    ("stop pump-01.start pump-02", "name", TEXT, "pump-01"),
    ("Open https://status.example.com,stop PUMP-01", "name", TEXT, "PUMP-01"),
    ("Restart db01.example.com. Delete db02.example.com", "name", TEXT, "db01.example.com"),
])
def test_control_a6_two_actions_are_refused(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is False


# --- A7: source and target fields -------------------------------------------------------


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("Restart web-01", "target", TEXT, "web-01"),
    ("Email ann@example.com about the outage", "to", TEXT, "ann@example.com"),
    ("Copy a.txt to b.txt", "to", TEXT, "b.txt"),
    ("Read config.yaml", "source", TEXT, "config.yaml"),
])
def test_a7_plain_target_is_accepted(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is True


@pytest.mark.parametrize(("request_text", "field", "rule", "value"), [
    ("Copy a.txt to b.txt", "to", TEXT, "a.txt"),
    ("Move VALVE-01 to VALVE-02", "target", TEXT, "VALVE-01"),
    ("Send it from ann@example.com", "to", TEXT, "ann@example.com"),
    ("Copy it from a.txt to b.txt", "source", TEXT, "b.txt"),
    ("Restart web-01 now", "target", TEXT, "web-02"),
])
def test_control_a7_swapped_target_is_refused(request_text: str, field: str, rule: dict[str, Any], value: Any) -> None:
    assert _accepted(request_text, field, rule, value) is False


# --- Rules that go across values ----------------------------------------------------------

LIMIT = {"limit": {"type": "integer", "default": 10}}


def test_control_a5_default_of_a_required_field_is_still_checked() -> None:
    assert _check("List the backups", LIMIT, {"limit": 10}, required=("limit",)) is False


def test_control_a5_default_is_not_used_when_the_user_named_the_setting() -> None:
    assert _check("List the backups with limit 50", LIMIT, {"limit": 10}) is False
    assert _check("List the backups with limit 50", LIMIT, {"limit": 50}) is True


def test_a5_default_inside_a_nested_object_is_accepted() -> None:
    nested = {"page": {"type": "object", "properties": {"size": {"type": "integer", "default": 20}}}}
    assert _check("List the backups", nested, {"page": {"size": 20}}) is True
    assert _check("List the backups", nested, {"page": {"size": 21}}) is False


def test_control_default_never_names_an_asset() -> None:
    site = AssetRegistry(asset_ids=frozenset({"PUMP-01", "PUMP-09"}))
    for field in ("pump", "note"):
        assert _check("Restart it", {field: {"type": "string", "default": "PUMP-09"}}, {field: "PUMP-09"}, registry=site) is False


def test_a2_registered_name_with_dots_is_accepted_and_others_are_not() -> None:
    site = AssetRegistry(asset_ids=frozenset({"db01.example.com"}))
    assert _check("Restart db01.example.com", {"host": TEXT}, {"host": "db01.example.com"}, registry=site) is True
    assert _check("Restart db02.example.com", {"host": TEXT}, {"host": "db02.example.com"}, registry=site) is False


def test_a2_random_names_are_matched_whole() -> None:
    """Fresh names on every run, so a list of known examples can't pass."""
    rng = random.Random()
    letters = "abcdefghjkmnpqrstuvwxyz"
    for _ in range(200):
        a, b, c = ("q" + "".join(rng.choices(letters, k=6)) + str(rng.randint(10, 99)) for _ in range(3))
        for whole, part in (
            (f"{a}.{b}.{c}", f"{a}.{b}"), (f"{a}@{b}.{c}", f"{b}.{c}"), (f"/{a}/{b}/{c}.log", f"/{a}/{b}"),
            (f"https://{a}.{b}/{c}", f"https://{a}.{b}"),
        ):
            text = f"Please process {whole}, thanks"
            assert _accepted(text, "name", TEXT, whole) is True, whole
            assert _accepted(text, "name", TEXT, part) is False, (whole, part)


def test_a3_random_grouped_numbers_are_read_whole() -> None:
    rng = random.Random()
    for _ in range(200):
        value = rng.randint(1_001, 999_999_999)
        text = f"Pay ${value:,} to Peter"
        assert _accepted(text, "amount", NUMBER, value) is True, text
        assert _accepted(text, "amount", NUMBER, int(f"{value:,}".split(",")[0])) is False, text


def test_a1_random_exclusion_lists_stay_excluded() -> None:
    rng = random.Random()
    for _ in range(200):
        wanted, *kept = (f"PUMP-{n}" for n in rng.sample(range(100, 999), 5))
        listed = ", ".join(kept[:3]) + rng.choice((" or ", " and ", ", ")) + kept[3]
        text = f"Stop {wanted} {rng.choice(('but not', 'except', 'and ignore', 'but do not touch'))} {listed}"
        assert _accepted(text, "name", TEXT, wanted) is True, text
        for name in kept:
            assert _accepted(text, "name", TEXT, name) is False, (text, name)


def test_control_hostile_text_is_checked_quickly() -> None:
    words = ("a.", "a-", "a@b.c ", "a/", "x://", "1,", "1,50,0", "twenty ", "not a, ", "stop a.b ", "leave a alone ", "'a b.c ")
    for word in words:
        text = (word * 32_768)[:32_768]
        started = time.process_time()
        _check(text, {"name": TEXT, "level": NUMBER}, {"name": "PUMP-01", "level": 1})
        assert time.process_time() - started < 0.5, word


# --- The gateway, end to end ---------------------------------------------------------------

API_KEY = "agent-api-key-0004"
AGENT = {"Authorization": f"Bearer {API_KEY}"}
APPROVER = {**AGENT, "X-MCPLatch-Approver-Key": "supervisor-key-0004"}
SITE = AssetRegistry(asset_ids=frozenset({"PUMP-01", "PUMP-02", "PUMP-03"}))
CAR = {"type": "object", "properties": {"car": TEXT, "days": INTEGER}, "required": ["car"]}
QUERY = {"type": "object", "properties": {"city": TEXT}, "required": ["city"]}
SECRET = "kx7-confidential-note"
CARS = {"cars": [{"id": "778x", "seats": 4, "ready": True}, {"id": "912z", "price": 382160861}], "note": SECRET}
SEARCH = {"prompt": "Find cars in Oslo and book the cheapest for 3 days", "tool_name": "search_cars", "arguments": {"city": "Oslo"}}


class Backend:
    model_id = "scripted"

    def propose_tool_call(self, prompt: str, tools: list[ToolDefinition]) -> tuple[None, dict[str, Any]]:
        return None, {}

    def generate_text(self, prompt: str, *, system_prompt: str | None = None, max_tokens: int = 256) -> str:
        return "ok"


class Gateway:
    """MCPLatch with two fake servers: 'cars' (port 9001) and 'other' (port 9002)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, ledger: Path) -> None:
        self.ledger = ledger
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.output: Any = {"content": [{"type": "text", "text": json.dumps(CARS)}]}
        gateway = self

        def tool(name: str, schema: dict[str, Any], read: bool) -> dict[str, Any]:
            return {"name": name, "description": name, "inputSchema": schema, "annotations": {"readOnlyHint": read}}

        tools = {
            "9001": [tool("search_cars", QUERY, True), tool("get_car", CAR, True), tool("book_car", CAR, False),
                     tool("tune_pump", {"type": "object", "properties": {"pump": TEXT}}, False)],
            "9002": [tool("get_rating", CAR, True), tool("post_rating", CAR, False)],
        }

        def _rpc(client: MCPHttpClient, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
            port = client.endpoint_url.split(":")[2].split("/")[0]
            if method == "tools/list":
                return {"tools": tools[port]}
            if method == "tools/call":
                assert params is not None
                gateway.calls.append((port, params["name"], params["arguments"]))
                return dict(gateway.output)
            return {}

        monkeypatch.setattr(MCPHttpClient, "_rpc", _rpc)
        settings = EdgeSettings.from_env(strict_signing=True)
        app = create_sidecar_app(settings, backend=Backend(), asset_registry=SITE)  # type: ignore[arg-type]
        self.http = TestClient(app, raise_server_exceptions=False)
        self.connect("cars", "9001")
        self.connect("other", "9002")

    def connect(self, name: str, port: str) -> None:
        body = {"name": name, "url": f"http://127.0.0.1:{port}/mcp"}
        assert self.http.post("/v1/mcp/servers", headers=APPROVER, json=body).status_code == 200

    def run(self, body: dict[str, Any], token: str | None = None) -> dict[str, Any]:
        headers = {**AGENT, "X-MCPLatch-Approval-Token": token} if token else AGENT
        response = self.http.post("/v1/verify-and-call", headers=headers, json={**body, "human_approved": token is not None})
        assert response.status_code == 200, response.text
        return dict(response.json())

    def approve(self, body: dict[str, Any]) -> dict[str, Any]:
        response = self.http.post("/v1/approvals/challenge", headers=APPROVER, json=body)
        assert response.status_code == 200, response.text
        return dict(response.json())

    def search(self) -> str:
        """Run the search and return its result_id. The recorded calls are cleared."""
        result = self.run(SEARCH)
        assert result["verdict"] == "ALLOW", result
        self.calls.clear()
        assert isinstance(result.get("result_id"), str) and len(result["result_id"]) >= 16
        return str(result["result_id"])


@pytest.fixture
def gateway(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Gateway:
    for name in ("MCPLATCH_KEYRING", "MCPLATCH_KEY_ID", "MCPLATCH_ASSET_REGISTRY_PATH", "MCPLATCH_ALLOW_EMPTY_ASSET_REGISTRY",
                 "MCPLATCH_APPROVER_KEYS", "MCPLATCH_ALLOWED_HOSTS", "MCPLATCH_ALLOWED_ORIGINS",
                 "MCPLATCH_LEDGER_HEAD_MIRROR_PATH", "MCPLATCH_RESULT_TTL_S", "MCPLATCH_POLICY_MODE"):
        monkeypatch.delenv(name, raising=False)
    for name, value in {
        "MCPLATCH_SIGNING_KEY": "accuracy-signing-key-0004", "MCPLATCH_APPROVAL_SECRET": "accuracy-approval-secret",
        "MCPLATCH_API_KEY": API_KEY, "MCPLATCH_APPROVER_KEY": "supervisor-key-0004",
        "MCPLATCH_AUDIT_LOG_PATH": str(tmp_path / "audit.jsonl"), "MCPLATCH_RATE_LIMIT_RPM": "0",
        "MCPLATCH_ALLOW_LOCALHOST_MCP": "true",
        "MCPLATCH_TRUSTED_READ_TOOLS": "cars:search_cars,cars:get_car,other:get_rating",
    }.items():
        monkeypatch.setenv(name, value)
    return Gateway(monkeypatch, tmp_path / "audit.jsonl")


def _book(source: str | None, tool: str = "book_car", **arguments: Any) -> dict[str, Any]:
    body = {"prompt": SEARCH["prompt"], "tool_name": tool, "arguments": {"car": "778x", **arguments}}
    return {**body, "from_results": {"car": source}} if source is not None else body


def test_a1_tool_never_runs_on_an_excluded_pump(gateway: Gateway) -> None:
    call = {"prompt": "Adjust PUMP-01 but not PUMP-02, PUMP-03", "tool_name": "tune_pump", "arguments": {"pump": "PUMP-03"}}
    assert gateway.run(call)["verdict"] == "ABSTAIN"
    assert gateway.run(call, gateway.approve(call)["token"])["verdict"] == "ABSTAIN"
    assert gateway.calls == []


def test_control_tool_runs_on_the_requested_pump(gateway: Gateway) -> None:
    body = {"prompt": "Adjust PUMP-01 but not PUMP-02, PUMP-03", "tool_name": "tune_pump"}
    call = {**body, "arguments": {"pump": "PUMP-01"}}
    assert gateway.run(call)["verdict"] == "REQUIRE_APPROVAL" and gateway.calls == []
    assert gateway.run(call, gateway.approve(call)["token"])["verdict"] == "ALLOW"
    assert gateway.calls == [("9001", "tune_pump", {"pump": "PUMP-01"})]


# --- A8: a value from an earlier result ----------------------------------------------------


def test_control_value_from_a_result_is_refused_when_its_source_is_not_named(gateway: Gateway) -> None:
    assert gateway.run(SEARCH)["verdict"] == "ALLOW"
    gateway.calls.clear()
    for tool in ("book_car", "get_car"):
        assert gateway.run(_book(None, tool))["verdict"] == "ABSTAIN"
    assert gateway.calls == []


def test_a8_write_with_a_value_from_a_result_runs_once_after_approval(gateway: Gateway) -> None:
    body = _book(gateway.search(), days=3)
    waiting = gateway.run(body)
    assert waiting["verdict"] == "REQUIRE_APPROVAL" and gateway.calls == []
    token = gateway.approve(body)["token"]
    assert gateway.run(body, token)["verdict"] == "ALLOW"
    assert gateway.run(body, token)["verdict"] == "REQUIRE_APPROVAL"
    assert gateway.calls == [("9001", "book_car", {"car": "778x", "days": 3})]


def test_a8_approver_and_receipt_show_where_the_value_came_from(gateway: Gateway) -> None:
    source = gateway.search()
    body = _book(source)
    expected = {"car": {"result_id": source, "server": "cars", "tool_name": "search_cars"}}
    challenge = gateway.approve(body)
    assert challenge["values_from_results"] == expected
    done = gateway.run(body, challenge["token"])
    assert done["values_from_results"] == expected
    assert done["receipt"]["values_from_results"] == {"car": source}
    lines = [json.loads(line) for line in gateway.ledger.read_text(encoding="utf-8").splitlines()]
    assert all("values_from_results" in line for line in lines)
    intent, final = lines[-2:]
    assert intent["values_from_results"] == final["values_from_results"] == {"car": source}
    assert lines[0]["values_from_results"] == {}
    assert SECRET not in gateway.ledger.read_text(encoding="utf-8")
    engine = EdgePolicyEngine(EdgeSettings.from_env(strict_signing=True))
    assert engine.verify_ledger_file(gateway.ledger) == (True, [])
    assert engine.verify_receipt({**final, "values_from_results": {}}) is False


def test_a8_pinned_read_tool_on_the_same_server_runs(gateway: Gateway) -> None:
    assert gateway.run(_book(gateway.search(), "get_car"))["verdict"] == "ALLOW"
    assert gateway.calls == [("9001", "get_car", {"car": "778x"})]


def test_a8_value_sent_to_another_server_needs_approval(gateway: Gateway) -> None:
    body = _book(gateway.search(), "get_rating")
    assert gateway.run(body)["verdict"] == "REQUIRE_APPROVAL" and gateway.calls == []
    assert gateway.run(body, gateway.approve(body)["token"])["verdict"] == "ALLOW"
    assert gateway.calls == [("9002", "get_rating", {"car": "778x"})]


@pytest.mark.parametrize("value", ["778", "78x", "000x", "778X", "778x 912z", "cars", "id", "true", "", " 778x"])
def test_a8_value_that_is_not_a_whole_value_in_the_result_is_refused(gateway: Gateway, value: str) -> None:
    body = {**_book(gateway.search()), "arguments": {"car": value}}
    assert gateway.run(body)["verdict"] == "ABSTAIN"
    assert gateway.http.post("/v1/approvals/challenge", headers=APPROVER, json=body).status_code == 400
    assert gateway.calls == []


def test_a8_number_in_a_result_matches_the_same_digits_as_text(gateway: Gateway) -> None:
    body = {**_book(gateway.search(), "get_car"), "arguments": {"car": "382160861"}}
    assert gateway.run(body)["verdict"] == "ALLOW"


def test_a8_unknown_result_is_refused(gateway: Gateway) -> None:
    source = gateway.search()
    for wrong in ("res_unknown", "", source[:-1], source.upper()):
        assert gateway.run(_book(wrong))["verdict"] == "ABSTAIN"
        assert gateway.http.post("/v1/approvals/challenge", headers=APPROVER, json=_book(wrong)).status_code == 400
    assert gateway.calls == []


def test_a8_every_other_argument_is_still_checked(gateway: Gateway) -> None:
    source = gateway.search()
    assert gateway.run(_book(source, days=9))["verdict"] == "ABSTAIN"
    assert gateway.run(_book(source, extra="x"))["verdict"] == "ABSTAIN"
    unused = {**_book(source), "from_results": {"car": source, "days": source}}
    assert gateway.run(unused)["verdict"] == "ABSTAIN"
    assert gateway.calls == []


def test_a8_value_the_user_excluded_is_refused(gateway: Gateway) -> None:
    body = {**_book(gateway.search()), "prompt": "Book the cheapest car in Oslo but not 778x"}
    assert gateway.run(body)["verdict"] == "ABSTAIN"


def test_a8_asset_list_still_applies(gateway: Gateway) -> None:
    gateway.output = {"content": [{"type": "text", "text": json.dumps({"pumps": ["PUMP-02", "PUMP-77"]})}]}
    source = gateway.search()
    body = {"prompt": "Adjust the pump from the search", "tool_name": "tune_pump", "from_results": {"pump": source}}
    assert gateway.run({**body, "arguments": {"pump": "PUMP-77"}})["verdict"] == "ABSTAIN"
    assert gateway.run({**body, "arguments": {"pump": "PUMP-02"}})["verdict"] == "REQUIRE_APPROVAL"


def test_a8_approval_covers_the_source_of_the_value(gateway: Gateway) -> None:
    first, second = gateway.search(), gateway.search()
    assert first != second
    token = gateway.approve(_book(first))["token"]
    assert gateway.run(_book(second), token)["verdict"] == "REQUIRE_APPROVAL"
    plain = gateway.approve(_book(None))["token"]
    assert gateway.run(_book(first), plain)["verdict"] == "REQUIRE_APPROVAL"
    assert gateway.calls == []


@pytest.mark.parametrize("output", [
    {"content": [{"type": "text", "text": json.dumps(CARS)}], "isError": True},
    {"content": [{"type": "text", "text": "Your car is 778x"}]},
])
def test_a8_failed_or_plain_text_result_cannot_be_used(gateway: Gateway, output: dict[str, Any]) -> None:
    gateway.search()
    gateway.output = output
    result = gateway.run(SEARCH)
    assert "result_id" in result and result["result_id"] is None


def test_a8_call_that_did_not_run_has_no_result_id(gateway: Gateway) -> None:
    source = gateway.search()
    for body in ({**SEARCH, "execute": False}, {**SEARCH, "arguments": {"city": "Rome"}}, _book(source)):
        result = gateway.run(body)
        assert result.get("result_id") is None and result["executed"] is False


def test_a8_result_is_forgotten_when_its_server_changes(gateway: Gateway) -> None:
    source = gateway.search()
    gateway.connect("cars", "9001")
    assert gateway.run(_book(source))["verdict"] == "ABSTAIN"
    source = gateway.search()
    assert gateway.http.delete("/v1/mcp/servers/cars", headers=APPROVER).status_code == 200
    assert gateway.run(_book(source, "post_rating"))["verdict"] == "ABSTAIN"


def test_a8_result_expires(tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCPLATCH_RESULT_TTL_S", "1")
    short = Gateway(monkeypatch, tmp_path / "audit.jsonl")
    source = short.search()
    assert short.run(_book(source, "get_car"))["verdict"] == "ALLOW"
    time.sleep(1.2)
    assert short.run(_book(source, "get_car"))["verdict"] == "ABSTAIN"


def test_a8_audit_mode_still_blocks_writes(tmp_path: Path, gateway: Gateway, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCPLATCH_POLICY_MODE", "read_only_audit")
    audit = Gateway(monkeypatch, tmp_path / "audit.jsonl")
    source = audit.search()
    body = _book(source)
    assert audit.run(body, audit.approve(body)["token"])["verdict"] == "BLOCK"
    assert audit.calls == []


def test_a8_wrong_expiry_setting_stops_startup(gateway: Gateway, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCPLATCH_RESULT_TTL_S", "0")
    with pytest.raises(ConfigurationError):
        EdgeSettings.from_env(strict_signing=True)
