#!/usr/bin/env python3
"""Record terminal runs: Cursor Agent Shell (hooks) and local zsh (userShell)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MARKDOWN_LOG = ROOT / "00handover_document/01ProcessNotes/终端运行检查记录.md"
TSV_LOG = ROOT / "Logs/terminal_runs.tsv"
JSONL_LOG = ROOT / "Logs/terminal_runs.jsonl"
COUNTER_FILE = ROOT / ".cursor/hooks/.terminal_log_counter"
DEDUP_FILE = ROOT / "Logs/.terminal_log_dedup"
MARKER = "<!-- AUTO_LOG_NEXT -->"
DEDUP_WINDOW_SEC = 2.0
MAX_CMD = 200
MAX_SUMMARY = 160
MAX_OUTPUT_STORE = 64_000


def _read_stdin_json() -> dict:
    raw = sys.stdin.read()
    if not raw.strip():
        return {}
    return json.loads(raw)


def _is_hook_self(command: str) -> bool:
    c = command.strip()
    if not c:
        return True
    return "log_terminal_run.py" in c and "userShell" not in c


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _summarize(
    stdout: str,
    stderr: str,
    exit_code: int | None,
    err: str | None,
) -> str:
    if err:
        text = err.strip().replace("\n", " ")
    else:
        parts = []
        if stdout.strip():
            parts.append(stdout.strip())
        if stderr.strip():
            parts.append(stderr.strip())
        text = " ".join(p.replace("\n", " ") for p in parts)
    if not text:
        if exit_code is None:
            return "执行失败（无输出）"
        return "无输出" if exit_code == 0 else f"失败 exit={exit_code}"
    if len(text) > MAX_SUMMARY:
        return text[: MAX_SUMMARY - 1] + "…"
    return text


def _short_command(command: str) -> str:
    cmd = " ".join(command.split())
    if len(cmd) > MAX_CMD:
        return cmd[: MAX_CMD - 1] + "…"
    return cmd


def _next_id() -> str:
    COUNTER_FILE.parent.mkdir(parents=True, exist_ok=True)
    day = datetime.now().strftime("%Y%m%d")
    seq = 0
    if COUNTER_FILE.exists():
        try:
            data = json.loads(COUNTER_FILE.read_text(encoding="utf-8"))
            if data.get("day") == day:
                seq = int(data.get("seq", 0))
        except (json.JSONDecodeError, ValueError, TypeError):
            seq = 0
    seq += 1
    COUNTER_FILE.write_text(
        json.dumps({"day": day, "seq": seq}, ensure_ascii=False),
        encoding="utf-8",
    )
    return f"T{seq:02d}"


def _ensure_markdown_template() -> None:
    if MARKDOWN_LOG.exists() and MARKER in MARKDOWN_LOG.read_text(encoding="utf-8"):
        return
    MARKDOWN_LOG.parent.mkdir(parents=True, exist_ok=True)
    header = f"""# 终端运行检查记录

> **全量**：Agent Shell（Hooks）+ 本机 zsh（`enable_terminal_log` / 集成终端配置）均写入本表、`terminal_runs.tsv`、`terminal_runs.jsonl`（含完整输出，截断 {MAX_OUTPUT_STORE} 字符）。

**最后更新流水**：（自动维护）

---

## 快速流水（新行插在标记下方）

| 时间 | ID | 来源 | 退出码 | 命令/目的（关键词） | 结论（一句话） |
|---|---|---|---|---|---|
{MARKER}

"""
    MARKDOWN_LOG.write_text(header, encoding="utf-8")


def _is_recent_duplicate(command: str, source: str) -> bool:
    key = hashlib.sha256(f"{source}:{command}".encode()).hexdigest()[:24]
    now = time.time()
    if DEDUP_FILE.exists():
        try:
            data = json.loads(DEDUP_FILE.read_text(encoding="utf-8"))
            if (
                data.get("key") == key
                and now - float(data.get("ts", 0)) < DEDUP_WINDOW_SEC
            ):
                return True
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
    DEDUP_FILE.parent.mkdir(parents=True, exist_ok=True)
    DEDUP_FILE.write_text(
        json.dumps({"key": key, "ts": now}, ensure_ascii=False),
        encoding="utf-8",
    )
    return False


def record_run(
    *,
    source: str,
    command: str,
    exit_code: int | None,
    stdout: str = "",
    stderr: str = "",
    err: str | None = None,
    event: str = "shell",
    duration_ms: int | None = None,
    sandbox: bool | None = None,
) -> str | None:
    if _is_hook_self(command):
        return None
    if _is_recent_duplicate(command, source):
        return None

    run_id = _next_id()
    now = datetime.now()
    time_hm = now.strftime("%H:%M")
    time_full = now.strftime("%Y-%m-%d %H:%M:%S")
    cmd_short = _short_command(command)
    exit_display = "—" if exit_code is None else str(exit_code)
    summary = _summarize(stdout, stderr, exit_code, err)
    output_full = "\n".join(
        x for x in (stdout, stderr) if x and x.strip()
    ).strip()
    if len(output_full) > MAX_OUTPUT_STORE:
        output_full = output_full[: MAX_OUTPUT_STORE - 20] + "\n…[truncated]"

    row = (
        f"| {time_hm} | {run_id} | {source} | {exit_display} | "
        f"`{_escape_cell(cmd_short)}` | {_escape_cell(summary)} |"
    )

    _ensure_markdown_template()
    text = MARKDOWN_LOG.read_text(encoding="utf-8")
    if MARKER not in text:
        text = text.rstrip() + f"\n{MARKER}\n"
    text = text.replace(MARKER, row + "\n" + MARKER, 1)
    tag = "hook" if source == "agent" else "user"
    text = re.sub(
        r"\*\*最后更新流水\*\*：[^\n]*",
        f"**最后更新流水**：{now.strftime('%Y-%m-%d %H:%M')}（{run_id}，{tag}）",
        text,
        count=1,
    )
    MARKDOWN_LOG.write_text(text, encoding="utf-8")

    TSV_LOG.parent.mkdir(parents=True, exist_ok=True)
    if not TSV_LOG.exists():
        TSV_LOG.write_text(
            "datetime\tid\tsource\texit_code\tevent\tduration_ms\tcommand\tsummary\n",
            encoding="utf-8",
        )
    with TSV_LOG.open("a", encoding="utf-8") as f:
        f.write(
            "\t".join(
                [
                    time_full,
                    run_id,
                    source,
                    exit_display,
                    event,
                    str(duration_ms if duration_ms is not None else ""),
                    cmd_short.replace("\t", " "),
                    summary.replace("\t", " "),
                ]
            )
            + "\n"
        )

    record = {
        "datetime": time_full,
        "id": run_id,
        "source": source,
        "exit_code": exit_code,
        "event": event,
        "duration_ms": duration_ms,
        "sandbox": sandbox,
        "command": command,
        "summary": summary,
        "output": output_full,
    }
    with JSONL_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return run_id


def _parse_post_tool_use(payload: dict) -> tuple[str, int | None, str, str, str | None]:
    tool_input = payload.get("tool_input") or {}
    command = tool_input.get("command") or ""
    stdout = ""
    stderr = ""
    exit_code: int | None = None
    raw_out = payload.get("tool_output")
    parsed: dict | None = None
    if isinstance(raw_out, dict):
        parsed = raw_out
    elif isinstance(raw_out, str) and raw_out.strip():
        try:
            loaded = json.loads(raw_out)
            if isinstance(loaded, dict):
                parsed = loaded
        except json.JSONDecodeError:
            stdout = raw_out
    if parsed is not None:
        stdout = str(parsed.get("stdout") or parsed.get("output") or "")
        stderr = str(parsed.get("stderr") or "")
        if parsed.get("exitCode") is not None:
            exit_code = int(parsed["exitCode"])
        elif parsed.get("exit_code") is not None:
            exit_code = int(parsed["exit_code"])
    return command, exit_code, stdout, stderr, None


def _parse_failure(payload: dict) -> tuple[str, int | None, str, str, str | None]:
    tool_input = payload.get("tool_input") or {}
    command = tool_input.get("command") or ""
    err = payload.get("error_message") or payload.get("failure_type") or "failure"
    return command, None, "", "", str(err)


def _parse_after_shell(payload: dict) -> tuple[str, int | None, str, str, str | None]:
    command = payload.get("command") or ""
    output = str(payload.get("output") or "")
    exit_code: int | None = None
    m = re.search(r"(?:exit(?:\s+code)?|last_exit_code)[:\s]+(\d+)", output, re.I)
    if m:
        exit_code = int(m.group(1))
    return command, exit_code, output, "", None


def _run_hook(event: str) -> int:
    payload = _read_stdin_json()
    sandbox = payload.get("sandbox")
    duration = payload.get("duration")
    duration_ms = duration if isinstance(duration, int) else None

    if event == "postToolUseFailure":
        command, exit_code, stdout, stderr, err = _parse_failure(payload)
        ev = "postToolUseFailure"
    elif event == "afterShellExecution":
        command, exit_code, stdout, stderr, err = _parse_after_shell(payload)
        ev = "afterShellExecution"
    else:
        command, exit_code, stdout, stderr, err = _parse_post_tool_use(payload)
        ev = "postToolUse"

    try:
        record_run(
            source="agent",
            command=command,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            err=err,
            event=ev,
            duration_ms=duration_ms,
            sandbox=sandbox if isinstance(sandbox, bool) else None,
        )
    except OSError as exc:
        print(f"log_terminal_run: write failed: {exc}", file=sys.stderr)
    return 0


def _run_user_shell(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="log_terminal_run.py userShell")
    parser.add_argument("--exit-code", type=int, required=True)
    parser.add_argument("--command", required=True)
    parser.add_argument("--output", default="", help="Captured stdout+stderr")
    parser.add_argument("--output-file", default="", help="Read output from file")
    args = parser.parse_args(argv)
    output = args.output
    if args.output_file:
        path = Path(args.output_file)
        if path.is_file():
            output = path.read_text(encoding="utf-8", errors="replace")
    try:
        record_run(
            source="user",
            command=args.command,
            exit_code=args.exit_code,
            stdout=output,
            stderr="",
            event="userShell",
        )
    except OSError as exc:
        print(f"log_terminal_run: write failed: {exc}", file=sys.stderr)
    return 0


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == "userShell":
        return _run_user_shell(sys.argv[2:])
    event = sys.argv[1] if len(sys.argv) > 1 else "postToolUse"
    return _run_hook(event)


if __name__ == "__main__":
    raise SystemExit(main())