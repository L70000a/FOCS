#!/usr/bin/env bash
# Claude Code statusline script
# Input: JSON via stdin

input=$(cat)

# ── ANSI color helpers ─────────────────────────────────────────────────────────
bold="\033[1m"
reset="\033[0m"
purple="\033[35m"
cyan="\033[36m"
yellow="\033[33m"
red="\033[31m"
green="\033[32m"
gray="\033[90m"

# ── 1. Model display name (purple bold, [brackets]) ───────────────────────────
model_name=$(echo "$input" | jq -r '.model.display_name // "Unknown"')
seg_model="${bold}${purple}[${model_name}]${reset}"

# ── 2. Current directory (basename only, cyan) ────────────────────────────────
cwd=$(echo "$input" | jq -r '.workspace.current_dir // .cwd // ""')
[ -z "$cwd" ] && cwd="$(pwd)"
dir_base="$(basename "$cwd")"
seg_dir="${cyan}${dir_base}${reset}"

# ── 3. Git branch + dirty flag ────────────────────────────────────────────────
seg_git=""
if git_root=$(git -C "$cwd" --no-optional-locks rev-parse --show-toplevel 2>/dev/null); then
    branch=$(git -C "$cwd" --no-optional-locks symbolic-ref --short HEAD 2>/dev/null \
             || git -C "$cwd" --no-optional-locks rev-parse --short HEAD 2>/dev/null \
             || echo "detached")
    dirty=$(git -C "$cwd" --no-optional-locks status --porcelain 2>/dev/null)
    if [ -n "$dirty" ]; then
        seg_git="git:(${yellow}${branch}${reset}${red}*${reset})"
    else
        seg_git="git:(${yellow}${branch}${reset})"
    fi
fi

# ── 4. Claude Code version (gray) ─────────────────────────────────────────────
cc_version=$(echo "$input" | jq -r '.version // "?"')
seg_version="${gray}CC v${cc_version}${reset}"

# ── 5. Context usage progress bar ─────────────────────────────────────────────
used_pct=$(echo "$input" | jq -r '.context_window.used_percentage // empty')

# Fallback: parse from transcript_path if available
if [ -z "$used_pct" ]; then
    transcript=$(echo "$input" | jq -r '.transcript_path // empty')
    if [ -n "$transcript" ] && [ -f "$transcript" ]; then
        # Extract last usage line from transcript (JSONL format)
        last_usage=$(grep -o '"used_percentage":[0-9.]*' "$transcript" 2>/dev/null | tail -1 | grep -o '[0-9.]*$')
        [ -n "$last_usage" ] && used_pct="$last_usage"
    fi
fi

if [ -n "$used_pct" ]; then
    # Round to integer
    pct_int=$(printf "%.0f" "$used_pct" 2>/dev/null || echo "0")
    # Build 10-block progress bar
    filled=$(( pct_int * 10 / 100 ))
    [ $filled -gt 10 ] && filled=10
    empty=$(( 10 - filled ))
    bar=""
    for ((i=0; i<filled; i++)); do bar="${bar}█"; done
    for ((i=0; i<empty;  i++)); do bar="${bar}░"; done
    # Color based on usage
    if [ "$pct_int" -lt 50 ]; then
        bar_color="$green"
    elif [ "$pct_int" -le 80 ]; then
        bar_color="$yellow"
    else
        bar_color="$red"
    fi
    seg_context="${bar_color}Context [${bar}] ${pct_int}%${reset}"
else
    seg_context="${gray}Context [??????????] ?%${reset}"
fi

# ── 6. Session cost estimate (green) ─────────────────────────────────────────
seg_cost=""
total_in=$(echo "$input"  | jq -r '.context_window.total_input_tokens  // 0')
total_out=$(echo "$input" | jq -r '.context_window.total_output_tokens // 0')
if [ "$total_in" != "0" ] || [ "$total_out" != "0" ]; then
    cost=$(awk "BEGIN { printf \"%.2f\", ($total_in * 3 / 1000000) + ($total_out * 15 / 1000000) }")
    seg_cost="${green}\$${cost}${reset}"
fi

# ── 7. Code line changes from .cost fields ────────────────────────────────────
seg_lines=""
lines_added=$(echo "$input"   | jq -r '.cost.total_lines_added   // empty' 2>/dev/null)
lines_removed=$(echo "$input" | jq -r '.cost.total_lines_removed // empty' 2>/dev/null)
if [ -n "$lines_added" ] || [ -n "$lines_removed" ]; then
    parts=""
    [ -n "$lines_added"   ] && parts="${green}+${lines_added}${reset}"
    [ -n "$lines_removed" ] && parts="${parts} ${yellow}-${lines_removed}${reset}"
    seg_lines="$parts"
fi

# ── 8. Token usage from stdin JSON (context_window fields) ────────────────────
seg_tokens=""
tok_in=$(echo "$input"  | jq -r '.context_window.total_input_tokens  // 0' 2>/dev/null)
tok_out=$(echo "$input" | jq -r '.context_window.total_output_tokens // 0' 2>/dev/null)

# Fallback to current_usage if totals are both 0
if [ "$tok_in" = "0" ] && [ "$tok_out" = "0" ]; then
    tok_in=$(echo "$input"  | jq -r '.context_window.current_usage.input_tokens  // 0' 2>/dev/null)
    tok_out=$(echo "$input" | jq -r '.context_window.current_usage.output_tokens // 0' 2>/dev/null)
fi

if [ "$tok_in" != "0" ] || [ "$tok_out" != "0" ]; then
    # Format: >= 1000 → X.Xk, else plain number
    fmt_tokens() {
        local n="$1"
        if [ "$n" -ge 1000 ] 2>/dev/null; then
            awk "BEGIN { printf \"%.1fk\", $n / 1000 }"
        else
            echo "$n"
        fi
    }
    fmt_in=$(fmt_tokens "$tok_in")
    fmt_out=$(fmt_tokens "$tok_out")
    blue="\033[34m"
    seg_tokens="${blue}Tokens: ${fmt_in} in / ${fmt_out} out${reset}"
fi

# ── 9. Tool call counts from transcript JSONL ─────────────────────────────────
seg_tools=""
# reuse $transcript variable from above
if [ -n "$transcript" ] && [ -f "$transcript" ]; then
    tool_counts=$(jq -rs '
      [.[] | select(.role == "assistant") | .content // [] | .[] | select(.type == "tool_use") | .name] |
      group_by(.) | map({name: .[0], count: length}) | sort_by(-.count) | .[0:5]
    ' "$transcript" 2>/dev/null)
    if [ -n "$tool_counts" ] && [ "$tool_counts" != "null" ] && [ "$tool_counts" != "[]" ]; then
        white="\033[97m"
        tool_str=""
        while IFS= read -r entry; do
            tname=$(echo "$entry" | jq -r '.name'  2>/dev/null)
            tcount=$(echo "$entry" | jq -r '.count' 2>/dev/null)
            if [ -n "$tname" ] && [ -n "$tcount" ]; then
                [ -n "$tool_str" ] && tool_str="${tool_str} "
                tool_str="${tool_str}${green}✓${reset} ${white}${tname}${reset} ${gray}x${tcount}${reset}"
            fi
        done < <(echo "$tool_counts" | jq -c '.[]' 2>/dev/null)
        [ -n "$tool_str" ] && seg_tools="$tool_str"
    fi
fi

# ── Terminal width detection ───────────────────────────────────────────────────
term_width=$(tput cols 2>/dev/null)
if [ -z "$term_width" ] || [ "$term_width" -eq 0 ] 2>/dev/null; then
    term_width="${COLUMNS:-120}"
fi

# ── Assemble segments separated by " | " ──────────────────────────────────────
sep=" | "

if [ "$term_width" -ge 130 ]; then
    # ── Wide (≥130): single line, all segments ─────────────────────────────────
    output="${seg_model}${sep}${seg_dir}"
    [ -n "$seg_git"    ] && output="${output}${sep}${seg_git}"
    output="${output}${sep}${seg_version}${sep}${seg_context}"
    [ -n "$seg_cost"   ] && output="${output}${sep}${seg_cost}"
    [ -n "$seg_lines"  ] && output="${output}${sep}${seg_lines}"
    [ -n "$seg_tokens" ] && output="${output}${sep}${seg_tokens}"
    [ -n "$seg_tools"  ] && output="${output}${sep}${seg_tools}"
    printf "%b\n" "$output"

elif [ "$term_width" -ge 80 ]; then
    # ── Medium (80–129): two lines ─────────────────────────────────────────────
    # Line 1: model | dir | git | version
    line1="${seg_model}${sep}${seg_dir}"
    [ -n "$seg_git" ] && line1="${line1}${sep}${seg_git}"
    line1="${line1}${sep}${seg_version}"
    # Line 2: context | cost/tokens | lines | tools
    line2="${seg_context}"
    [ -n "$seg_cost"   ] && line2="${line2}${sep}${seg_cost}"
    [ -n "$seg_tokens" ] && line2="${line2}${sep}${seg_tokens}"
    [ -n "$seg_lines"  ] && line2="${line2}${sep}${seg_lines}"
    [ -n "$seg_tools"  ] && line2="${line2}${sep}${seg_tools}"
    printf "%b\n%b\n" "$line1" "$line2"

else
    # ── Narrow (<80): minimal single line ─────────────────────────────────────
    output="${seg_model}${sep}${seg_dir}${sep}${seg_context}"
    printf "%b\n" "$output"
fi
