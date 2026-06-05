# Claude Code Statusline 导出包

包含三个文件：

- `statusline.sh` —— 状态栏脚本本体（所有显示逻辑都在这里）
- `settings-snippet.json` —— 要合并进 `~/.claude/settings.json` 的配置片段
- `README.md` —— 本说明

## 它显示什么

按终端宽度自适应：
- **≥130 列**：单行显示全部 —— `[模型] | 目录 | git:(分支*) | CC 版本 | Context 进度条 | $花费 | +增/-删 | Tokens | 工具调用统计`
- **80–129 列**：两行显示
- **<80 列**：极简单行（模型 | 目录 | 上下文）

## 在另一台电脑上安装

前置：目标机器需要装好 `jq` 和 `awk`（`bash`/`git`/`tput` 一般自带）。
- Ubuntu/Debian: `sudo apt install jq gawk`
- macOS: `brew install jq`

### 步骤

1. 把 `statusline.sh` 放到目标机器的 `~/.claude/` 下：
   ```bash
   mkdir -p ~/.claude
   cp statusline.sh ~/.claude/statusline.sh
   chmod +x ~/.claude/statusline.sh
   ```

2. 把 `settings-snippet.json` 里的 `statusLine` 字段合并进 `~/.claude/settings.json`。
   - 如果该文件不存在，直接复制：
     ```bash
     cp settings-snippet.json ~/.claude/settings.json
     ```
   - 如果已存在且有其他配置，用 jq 合并（不覆盖原有内容）：
     ```bash
     tmp=$(mktemp)
     jq -s '.[0] * .[1]' ~/.claude/settings.json settings-snippet.json > "$tmp" \
       && mv "$tmp" ~/.claude/settings.json
     ```

3. 重启 Claude Code（或新开一个会话），状态栏即生效。

## 说明
- 配置里用的是 `~/.claude/statusline.sh`（家目录相对路径），所以换任何机器、任何用户名都不用改路径。
- 花费估算按 $3/Mtok 输入、$15/Mtok 输出计算（Opus 价位），如果你常用别的模型可自行修改脚本第 86 行。
