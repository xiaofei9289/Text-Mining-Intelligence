# Record every command in this repo (user shell).
# Auto-loaded: Cursor integrated terminal (.vscode/settings.json)
# Manual: source scripts/enable_terminal_log.zsh
# Full output when using: scripts/tmi-run <command>

[[ -n "${_TMI_LOG_ALREADY:-}" ]] && return 0
export _TMI_LOG_ALREADY=1

typeset -g _TMI_PROJECT_ROOT
_TMI_PROJECT_ROOT="$(cd "${0:A:h}/.." && pwd)"
typeset -g _TMI_LOG_PY="$_TMI_PROJECT_ROOT/.cursor/hooks/log_terminal_run.py"

_tmi_resolve_root() {
  if [[ -f "$PWD/.cursor/hooks/log_terminal_run.py" ]]; then
    _TMI_PROJECT_ROOT="$PWD"
    _TMI_LOG_PY="$_TMI_PROJECT_ROOT/.cursor/hooks/log_terminal_run.py"
  fi
}

_tmi_log_preexec() {
  _tmi_resolve_root
  _TMI_LAST_CMD="$1"
}

_tmi_log_precmd() {
  local cmd exit_code
  [[ -n "${_TMI_LAST_CMD:-}" ]] || return
  [[ -f "$_TMI_LOG_PY" ]] || return
  [[ "$PWD" == "$_TMI_PROJECT_ROOT"* ]] || return
  cmd="$_TMI_LAST_CMD"
  unset _TMI_LAST_CMD
  exit_code=$?
  [[ "$cmd" == *log_terminal_run.py* ]] && return
  python3 "$_TMI_LOG_PY" userShell \
    --exit-code "$exit_code" \
    --command "$cmd" \
    --output "" 2>/dev/null || true
}

autoload -Uz add-zsh-hook
add-zsh-hook preexec _tmi_log_preexec
add-zsh-hook precmd _tmi_log_precmd

echo "[TMI] 本机每条命令已记录（摘要）；完整输出请用 scripts/tmi-run …"