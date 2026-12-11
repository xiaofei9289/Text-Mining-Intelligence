# Add to ~/.zshrc (one time) so ANY terminal logs when you cd into this project:
#
#   source /path/to/09text_mining_intelligence/scripts/install_terminal_log_chpwd.zsh
#
# Or copy the _tmi_chpwd function below into ~/.zshrc.

_tmi_chpwd() {
  local marker=".cursor/hooks/log_terminal_run.py"
  if [[ -f "$PWD/$marker" ]] && [[ -z "${_TMI_LOG_ALREADY:-}" ]]; then
    # shellcheck source=/dev/null
    source "$PWD/scripts/enable_terminal_log.zsh"
  fi
}

if [[ -n "$ZSH_VERSION" ]]; then
  autoload -Uz add-zsh-hook 2>/dev/null
  add-zsh-hook chpwd _tmi_chpwd 2>/dev/null || chpwd_functions+=(_tmi_chpwd)
  # Current directory if already in project
  [[ -f "$PWD/.cursor/hooks/log_terminal_run.py" ]] && _tmi_chpwd
fi