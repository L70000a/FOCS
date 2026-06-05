#!/usr/bin/env bash
set -euo pipefail

# Resolve the directory this script lives in (works regardless of cwd)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── Color helpers ──────────────────────────────────────────────────────────────
_bold="\033[1m"
_reset="\033[0m"
_green="\033[32m"
_yellow="\033[33m"
_red="\033[31m"
_cyan="\033[36m"

info()    { printf "${_cyan}[INFO]${_reset}  %s\n" "$*"; }
ok()      { printf "${_green}[OK]${_reset}    %s\n" "$*"; }
warn()    { printf "${_yellow}[WARN]${_reset}  %s\n" "$*"; }
error()   { printf "${_red}[ERROR]${_reset} %s\n" "$*" >&2; }
step()    { printf "\n${_bold}%s${_reset}\n" "$*"; }
die()     { error "$*"; exit 1; }

# ── Step 1/3: Check and install dependencies ───────────────────────────────────
step "[1/3] Checking dependencies: jq and awk"

install_pkg() {
    local pkg="$1"
    local apt_pkg="${2:-$1}"   # optional override for apt package name
    info "Attempting to install '$pkg' ..."

    if command -v apt-get &>/dev/null; then
        info "Using apt-get ..."
        sudo apt-get install -y "$apt_pkg"
    elif command -v dnf &>/dev/null; then
        info "Using dnf ..."
        sudo dnf install -y "$pkg"
    elif command -v yum &>/dev/null; then
        info "Using yum ..."
        sudo yum install -y "$pkg"
    elif command -v brew &>/dev/null; then
        info "Using brew ..."
        brew install "$pkg"
    elif command -v pacman &>/dev/null; then
        info "Using pacman ..."
        sudo pacman -S --noconfirm "$pkg"
    elif command -v apk &>/dev/null; then
        info "Using apk ..."
        sudo apk add --no-cache "$pkg"
    else
        die "No supported package manager found (apt-get/dnf/yum/brew/pacman/apk). Please install '$pkg' manually and re-run this script."
    fi
}

# Check jq
if command -v jq &>/dev/null; then
    ok "jq found: $(command -v jq)"
else
    warn "jq not found, attempting auto-install ..."
    install_pkg "jq" "jq"
    command -v jq &>/dev/null || die "jq installation failed. Please install jq manually (https://stedolan.github.io/jq/) and re-run."
    ok "jq installed successfully."
fi

# Check awk
if command -v awk &>/dev/null; then
    ok "awk found: $(command -v awk)"
else
    warn "awk not found, attempting auto-install ..."
    install_pkg "gawk" "gawk"
    command -v awk &>/dev/null || die "awk installation failed. Please install gawk manually and re-run."
    ok "awk installed successfully."
fi

# ── Step 2/3: Ensure ~/.claude directory exists ────────────────────────────────
step "[2/3] Preparing ~/.claude directory"

CLAUDE_DIR="$HOME/.claude"
if [ -d "$CLAUDE_DIR" ]; then
    info "Directory $CLAUDE_DIR already exists, using it as-is."
else
    info "Creating $CLAUDE_DIR ..."
    mkdir -p "$CLAUDE_DIR"
    ok "Created $CLAUDE_DIR"
fi

# ── Step 3/3: Install statusline.sh and merge settings.json ───────────────────
step "[3/3] Installing statusline script and merging settings"

# --- 3a. Copy statusline.sh ---
SRC_STATUSLINE="$SCRIPT_DIR/statusline.sh"
DST_STATUSLINE="$CLAUDE_DIR/statusline.sh"

[ -f "$SRC_STATUSLINE" ] || die "Source file not found: $SRC_STATUSLINE"

info "Copying statusline.sh -> $DST_STATUSLINE"
cp "$SRC_STATUSLINE" "$DST_STATUSLINE"
chmod +x "$DST_STATUSLINE"
ok "statusline.sh installed and marked executable."

# --- 3b. Merge settings-snippet.json into settings.json ---
SNIPPET="$SCRIPT_DIR/settings-snippet.json"
SETTINGS="$CLAUDE_DIR/settings.json"

[ -f "$SNIPPET" ] || die "Source file not found: $SNIPPET"

if [ ! -f "$SETTINGS" ]; then
    info "settings.json does not exist, copying snippet directly -> $SETTINGS"
    cp "$SNIPPET" "$SETTINGS"
    ok "settings.json created from snippet."
else
    info "settings.json already exists, merging statusLine config ..."

    # Validate existing settings.json is legal JSON before touching it
    if ! jq empty "$SETTINGS" 2>/dev/null; then
        die "Existing $SETTINGS is not valid JSON. Aborting to avoid data loss. Please fix or remove it and re-run."
    fi

    # Merge: existing fields take lower priority, snippet values win for overlapping keys
    # Write to a tmp file first, then atomically mv back
    TMP_SETTINGS="$(mktemp "${CLAUDE_DIR}/.settings.json.tmp.XXXXXX")"
    if jq -s '.[0] * .[1]' "$SETTINGS" "$SNIPPET" > "$TMP_SETTINGS"; then
        mv "$TMP_SETTINGS" "$SETTINGS"
        ok "settings.json updated — statusLine config merged successfully."
    else
        rm -f "$TMP_SETTINGS"
        die "jq merge failed. settings.json was NOT modified."
    fi
fi

# ── Done ───────────────────────────────────────────────────────────────────────
printf "\n${_bold}${_green}安装完成，重启 Claude Code 生效。${_reset}\n\n"
printf "  Statusline script : %s\n" "$DST_STATUSLINE"
printf "  Settings file     : %s\n" "$SETTINGS"
printf "\n"
