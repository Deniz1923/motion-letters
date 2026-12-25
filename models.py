"""Sends images and text to a model through the Claude Code or Codex CLI, with every tool switched off."""
import base64, io, json, subprocess, tempfile, time
from pathlib import Path

FONT = str(Path(__file__).with_name("DejaVuSans-Bold.ttf"))


def image_block(im):
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return {"type": "image", "source": {
        "type": "base64", "media_type": "image/png", "data": base64.b64encode(buf.getvalue()).decode()}}


# everything that could run code, open files or reach the web; the solver may only look and think
CODEX_OFF = ("shell_tool unified_exec view_image image_generation browser_use browser_use_external in_app_browser apps "
             "plugins remote_plugin sleep_tool tool_suggest code_mode code_mode_only code_mode_host goals "
             "multi_agent multi_agent_v2").split()


def call_codex(content, model, effort):
    """Same contract as call(), through the Codex CLI. tools lists what the model tried to call.
    Its code tool stays listed but every call fails (code_mode_host is off), so nothing runs."""
    with tempfile.TemporaryDirectory() as cwd:
        cmd = ["codex", "exec", "--json", "--ephemeral", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check",
               "-s", "read-only", "-C", cwd, "-m", model, "-c", f'model_reasoning_effort="{effort}"', "-c", 'web_search="disabled"']
        for f in CODEX_OFF:
            cmd += ["--disable", f]
        images = [b for b in content if b["type"] == "image"]
        for i, b in enumerate(images):
            path = Path(cwd, f"frame{i + 1}.png")
            path.write_bytes(base64.b64decode(b["source"]["data"]))
            cmd += ["-i", str(path)]
        start = time.time()
        try:
            p = subprocess.run([*cmd, "-"], input="\n".join(b["text"] for b in content if b["type"] == "text"),
                               capture_output=True, text=True, cwd=cwd, timeout=1500)
        except subprocess.TimeoutExpired as e:
            return dict(raw=None, error=repr(e)[:300])
    events = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
    items = [e["item"] for e in events if e.get("type") == "item.completed"]
    text = [i["text"] for i in items if i["type"] == "agent_message"]
    usage = next((e["usage"] for e in events if e.get("type") == "turn.completed"), None)
    bad = [str(e)[:300] for e in events if e.get("type") in ("error", "turn.failed")]
    ok = p.returncode == 0 and text and usage
    return dict(raw=text[-1] if text else None, error=None if ok else (bad or [p.stderr[-300:] or "no output"])[-1],
                usage=usage, ms=round(1000 * (time.time() - start)), models=[model],
                tools=[i["type"] for i in items if i["type"] not in ("agent_message", "reasoning", "error")],
                notes=[str(i)[:300] for i in items if i["type"] == "error"])


def call(content, model, effort):
    if model.startswith("gpt-"):
        return call_codex(content, model, effort)
    msg = json.dumps({"type": "user", "message": {"role": "user", "content": content}})
    # no tools, no project files, empty cwd: the solver cannot reach this generator or run code
    cmd = ["claude", "-p", "--model", model, "--effort", effort, "--tools", "", "--strict-mcp-config", "--safe-mode",
           "--no-session-persistence", "--system-prompt", "You solve puzzles.", "--verbose",
           "--input-format", "stream-json", "--output-format", "stream-json"]
    row = {}
    try:
        with tempfile.TemporaryDirectory() as cwd:
            p = subprocess.run(cmd, input=msg + "\n", capture_output=True, text=True, cwd=cwd, timeout=1500)
        events = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
        res = next(e for e in reversed(events) if e.get("type") == "result")
        init = next((e for e in events if e.get("subtype") == "init"), {})
        row |= dict(raw=res.get("result"), error=res.get("result") if res.get("is_error") else None,
                    usage=res.get("usage"), ms=res.get("duration_ms"), tools=init.get("tools"),
                    models=list(res.get("modelUsage", {})))
    except (subprocess.TimeoutExpired, StopIteration, json.JSONDecodeError) as e:
        row |= dict(raw=None, error=repr(e)[:300])
    return row
