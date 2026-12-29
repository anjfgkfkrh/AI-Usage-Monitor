# AIUsageMonitor (`ai-usage`)

Claude Pro (Claude Code CLI), ChatGPT Plus (Codex CLI), Google AI Pro (Antigravity CLI)의 **5시간 사용량**, **주간 사용량**, **초기화 시각**을 한눈에 확인하는 터미널 프로그램입니다.

별도의 API 키나 설정 파일 없이, 각 CLI의 기존 로그인 인증을 자동으로 재사용합니다.

![AI Usage Monitor Preview](assets/preview.png)

## 설치

Python 3.10 이상이 필요합니다. (Linux / macOS 권장, Windows는 WSL2 권장)

### 방법 1: `uv` 또는 `pipx`로 바로 설치 (추천)

```bash
# uv 사용 시
uv tool install git+ssh://git@github.com/anjfgkfkrh/AI-Usage-Monitor.git

# pipx 사용 시
pipx install git+ssh://git@github.com/anjfgkfkrh/AI-Usage-Monitor.git
```

업데이트:
```bash
uv tool upgrade ai-usage-monitor   # uv
pipx upgrade ai-usage-monitor      # pipx
```

### 방법 2: `git clone` + 가상환경(`venv`) 설치

```bash
git clone git@github.com:anjfgkfkrh/AI-Usage-Monitor.git
cd AI-Usage-Monitor
python3 -m venv .venv
.venv/bin/pip install -e .

# 전역 명령어 등록
mkdir -p ~/.local/bin
ln -sf "$PWD/.venv/bin/ai-usage" ~/.local/bin/ai-usage
ln -sf "$PWD/.venv/bin/ai-usage-mcp" ~/.local/bin/ai-usage-mcp
```

> `~/.local/bin`이 `PATH`에 없다면 `~/.bashrc` 또는 `~/.zshrc`에 `export PATH="$HOME/.local/bin:$PATH"`를 추가하세요.

## 사용법

```bash
# 단발성 조회 (게이지 + 퍼센트 + 초기화 시각)
ai-usage

# 실시간 자동 갱신 대시보드 (1분 단위 고정, r: 즉시 새로고침, q: 종료)
ai-usage --watch

# 시간 단위마다 한도를 몇 % 썼는지 보기 (percent-total: 누적 사용률, --limit weekly: 주간 한도)
ai-usage --watch --metric percent

# AI 에이전트 / 스크립트용 JSON 출력 (60초 이내 재호출 시 직전 조회 결과 반환)
ai-usage --json

# 60초 캐시를 무시하고 강제 최신화
ai-usage --json --force

# 특정 서비스만 필터링 (claude, codex/gpt, antigravity/gemini)
ai-usage --json --provider claude
ai-usage -p gpt -p gemini
```

## 그래프
`--watch`에서 `m`: 비용 → 토큰 → 단위당 사용 % → 누적 사용률 %, `w`: % 그래프에서 5시간/주간 한도 전환. Y축은 화면에 보이는 최댓값에 맞춰집니다.

- **단위당 사용 %**: 각 시간 단위 동안 늘어난 한도 사용률. 한도가 초기화되면 초기화 뒤에 쓴 만큼을 셉니다. 범례는 구간 내 최댓값입니다.
- **누적 사용률 %**: 그 시점까지의 사용률(게이지와 같은 값). 범례는 현재값입니다.


사용률 %는 과거 기록을 제공하는 곳이 없어, 새로 조회할 때마다 `~/.cache/ai-usage-monitor/usage_history.jsonl`에 직접 기록합니다. 조회하지 않은 시간은 빈 구간이 되며, 3분 넘게 떨어져 있고 이웃한 시간 단위도 아닌 두 기록 사이의 증가량은 언제 썼는지 알 수 없어 단위당 그래프에 넣지 않습니다. 2일이 지난 기록은 1시간 간격으로 줄이고 90일까지 보관합니다(파일이 5MB를 넘을 때 정리). Claude의 모델별 주간 한도는 그래프에 표시하지 않습니다.

## 데이터 소스 (Zero-config)
- **Claude**: `~/.claude/.credentials.json` (macOS는 Keychain `Claude Code-credentials`) → Anthropic OAuth Usage API
- **GPT (Codex)**: `~/.codex/auth.json` → ChatGPT Usage API
- **Antigravity (Gemini & 3P)**: `agy usage --json`

## MCP 서버 (`ai-usage-mcp`)
Claude Code, Codex CLI, Antigravity CLI에서 `get_ai_usage` 도구로 사용량을 직접 조회할 수 있습니다 (60초 캐시 공유).

토큰을 아끼기 위해 사용률과 초기화 시각만 짧은 텍스트로 반환합니다. 토큰/비용 통계는 `ai-usage --json`으로 확인하세요.

```text
사용률(초기화 시각, 로컬) · 12/23 13:04 기준
claude: 5h 88.8% (14:30), weekly 9.4% (12/30 07:00)
codex: 5h 75% (14:37), weekly 27% (12/29 13:10)
```

```bash
# stdio MCP 서버 실행 (각 CLI가 자동 실행)
ai-usage-mcp

# 각 CLI에 MCP 서버 등록
claude mcp add -s user ai-usage -- ai-usage-mcp
codex mcp add ai-usage -- ai-usage-mcp
# Antigravity: ~/.gemini/antigravity/mcp_config.json의 mcpServers에
# "ai-usage": {"command": "ai-usage-mcp"} 추가
```
