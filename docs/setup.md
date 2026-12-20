# Set up MCPLatch

1. [Choose where to run it](#1-choose-where-to-run-it)
2. [Install and start it](#2-install-and-start-it)
3. [Connect your tools](#3-connect-your-tools)
4. [Connect your agent](#4-connect-your-agent)
5. [Keep it running](#5-keep-it-running)
6. [Check it before real use](#6-check-it-before-real-use)

Just want to see it work? Try the [quickstart](../README.md#quickstart) first. It uses a pretend pump server.

## 1. Choose where to run it

MCPLatch sits between your AI agent and your MCP servers:

```text
AI agent  -->  MCPLatch  -->  MCP servers (your real tools)
```

| Where | Good for | Watch out for |
|---|---|---|
| **The same computer as the agent** | Trying it out, personal use | An agent that can read your files can also read MCPLatch's keys |
| **Its own small computer or virtual machine, near your tools** | Real work. **Recommended.** | You need to set up the network so the agent can reach only MCPLatch |

Ideal places for real work:

| Your situation | Where to put it |
|---|---|
| Factory, plant or building systems | A small industrial PC or mini PC on site, between the office network and the equipment network |
| Company servers or a data center | A small Linux virtual machine on the management network |
| Cloud | A small Linux virtual machine in a private network, with no public address |
| Home lab or small office | A Mac mini, mini PC or Raspberry Pi 5 that stays on |

Avoid the agent's own container or user account, laptops that sleep, and serverless services. The log needs a permanent disk, and pending approvals are kept in memory.

Two rules matter more than the machine you pick:

- **The agent must not be able to reach the MCP servers directly.** Otherwise it can go around MCPLatch. Use a firewall so only MCPLatch can connect to them.
- **The agent must not be able to read MCPLatch's folder.** The keys and the log are there. On a shared computer, run MCPLatch under its own user account.

Don't put MCPLatch on the public internet. It has no built-in HTTPS.

MCPLatch doesn't need a GPU. Your local model can run on the same machine or a different one.

## 2. Install and start it

You need macOS or Linux, Git, and Python 3.11 or newer. On Debian and Ubuntu, also install `python3-venv`. On a Mac, don't use the Desktop or Documents folder, because macOS can stop background programs from reading them.

```bash
git clone https://github.com/abhishekaryan23/mcplatch.git ~/mcplatch
cd ~/mcplatch
./setup.sh
./start.sh
```

Or install the package, without the repository:

```bash
python3 -m venv ~/mcplatch/.venv
cd ~/mcplatch
.venv/bin/pip install mcplatch
.venv/bin/mcplatch init
.venv/bin/mcplatch serve --env-file .env
```

Both ways create a private `.env` file with new random keys and start MCPLatch at `http://127.0.0.1:8780`, where only this computer can reach it.

To check that it's running, open a second terminal:

```bash
curl http://127.0.0.1:8780/health
```

### Who gets which key

The keys are in `.env`.

| Key | Who has it |
|---|---|
| `MCPLATCH_API_KEY` | Your agent or app |
| `MCPLATCH_APPROVER_KEY` | Only the person who approves actions |
| `MCPLATCH_APPROVAL_SECRET`, `MCPLATCH_SIGNING_KEY` | Nobody else. They stay in `.env`. Keep a safe backup of the signing key, because you need it to check old log entries. |

## 3. Connect your tools

Edit `.env`, then restart MCPLatch:

| Setting | When to change it |
|---|---|
| `MCPLATCH_ALLOW_LOCALHOST_MCP=true` | Your MCP server runs on this computer |
| `MCPLATCH_ALLOW_PRIVATE_LAN_MCP=true` | Your MCP server runs on your private network |
| `MCPLATCH_ASSET_REGISTRY_PATH=data/assets.json` | Your tools use IDs. Put the allowed ones in that file, such as `["PUMP-01", "PUMP-07"]`. |
| `MCPLATCH_TRUSTED_READ_TOOLS=plant:read_pump` | You checked that a tool only reads. Every other tool needs approval. |

Then connect the server. Change the name and address to yours:

```bash
cd ~/mcplatch
set -a; source .env; set +a
curl http://127.0.0.1:8780/v1/mcp/servers \
  -H "Authorization: Bearer $MCPLATCH_API_KEY" \
  -H "X-MCPLatch-Approver-Key: $MCPLATCH_APPROVER_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "plant", "url": "http://127.0.0.1:8790/mcp"}'
```

**Connections aren't saved yet.** Run this command again each time MCPLatch restarts.

## 4. Connect your agent

Wherever your app would call a tool, send the call to MCPLatch instead. This example uses only Python's standard library:

```python
import json, os, urllib.request

def call_tool(user_message, tool_name, arguments):
    request = urllib.request.Request(
        "http://127.0.0.1:8780/v1/verify-and-call",
        data=json.dumps({"prompt": user_message, "tool_name": tool_name, "arguments": arguments}).encode(),
        headers={"Authorization": f"Bearer {os.environ['MCPLATCH_API_KEY']}", "Content-Type": "application/json"},
    )
    return json.load(urllib.request.urlopen(request))

result = call_tool("Stop PUMP-01", "stop_pump", {"pump": "PUMP-01"})
print(result["verdict"], result["tool_output"], result["violations"])
```

Send what the user really typed as `user_message`. Never let the model write it, because MCPLatch checks the call against those words.

| Verdict | What it means |
|---|---|
| `ALLOW` | The call passed. Check `executed` to see whether the tool ran. |
| `REQUIRE_APPROVAL` | A person must approve it. The quickstart shows [how to approve](../README.md#quickstart). |
| `ABSTAIN` | The call didn't match the user's words, or was malformed. See `violations`. |
| `BLOCK` | The current mode doesn't allow it |

### If the agent is on another computer

The simplest safe way is an SSH tunnel. Run this on the agent's computer:

```bash
ssh -N -L 8780:127.0.0.1:8780 you@mcplatch-computer
```

The agent can then use `http://127.0.0.1:8780`, and the traffic is encrypted. Use an SSH account that can't read the MCPLatch folder.

You can also put an HTTPS proxy in front of MCPLatch. Add its name to `MCPLATCH_ALLOWED_HOSTS`, such as `latch.example.com`.

## 5. Keep it running

### Linux

This runs MCPLatch under its own account and starts it with the computer:

```bash
sudo useradd --system --home-dir /opt/mcplatch --shell /usr/sbin/nologin mcplatch
sudo git clone https://github.com/abhishekaryan23/mcplatch.git /opt/mcplatch
sudo mkdir -p /opt/mcplatch/data
sudo chown -R mcplatch: /opt/mcplatch
sudo chmod 700 /opt/mcplatch
sudo -u mcplatch /opt/mcplatch/setup.sh
sudo tee /etc/systemd/system/mcplatch.service >/dev/null <<'EOF'
[Unit]
Description=MCPLatch
After=network-online.target
Wants=network-online.target

[Service]
User=mcplatch
WorkingDirectory=/opt/mcplatch
ExecStart=/opt/mcplatch/start.sh
Restart=on-failure
NoNewPrivileges=true
PrivateTmp=true
ProtectHome=true
ProtectSystem=strict
ReadWritePaths=/opt/mcplatch/data

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl enable --now mcplatch
```

Read its messages with `sudo journalctl -u mcplatch`.

### Mac

This starts MCPLatch when you log in:

```bash
mkdir -p ~/Library/LaunchAgents ~/mcplatch/data
cat > ~/Library/LaunchAgents/mcplatch.plist <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>mcplatch</string>
  <key>ProgramArguments</key><array><string>$HOME/mcplatch/start.sh</string></array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>$HOME/mcplatch/data/server.log</string>
  <key>StandardErrorPath</key><string>$HOME/mcplatch/data/server.log</string>
</dict>
</plist>
EOF
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/mcplatch.plist
```

To stop it, run `launchctl bootout gui/$(id -u)/mcplatch`.

## 6. Check it before real use

- [ ] From the agent's computer, a direct connection to an MCP server fails.
- [ ] The agent has only `MCPLATCH_API_KEY`, and can't open the MCPLatch folder.
- [ ] A call with the wrong ID returns `ABSTAIN`.
- [ ] A call that changes something returns `REQUIRE_APPROVAL`.
- [ ] The log passes its check:

```bash
cd ~/mcplatch
.venv/bin/mcplatch verify-ledger --env-file .env --ledger data/audit_receipts.jsonl
```

Back up `.env` and the `data` folder somewhere safe, and keep them apart. Anyone who has both the signing key and the log could change the log without being noticed.
