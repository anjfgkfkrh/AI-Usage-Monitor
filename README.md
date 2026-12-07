# AIUsageMonitor (`ai-usage`)

Claude Pro (Claude Code CLI), ChatGPT Plus (Codex CLI), Google AI Pro (Antigravity CLI)의 **5시간 사용량**, **주간 사용량**, **초기화 시각**을 한눈에 확인하는 터미널 프로그램입니다.

별도의 API 키나 설정 파일 없이, 각 CLI의 기존 로그인 인증을 자동으로 재사용합니다.

## 사용법

```bash
# 단발성 조회 (게이지 + 퍼센트 + 초기화 시각)
ai-usage

# 실시간 자동 갱신 대시보드 (1분 단위 고정, r: 즉시 새로고침, q: 종료)
ai-usage --watch

# AI 에이전트 / 스크립트용 JSON 출력 (60초 이내 재호출 시 직전 조회 결과 반환)
ai-usage --json

# 60초 캐시를 무시하고 강제 최신화
ai-usage --json --force

# 특정 서비스만 필터링 (claude, codex/gpt, antigravity/gemini)
ai-usage --json --provider claude
ai-usage -p gpt -p gemini
```

## 데이터 소스 (Zero-config)
- **Claude**: `~/.claude/.credentials.json` → Anthropic OAuth Usage API
- **GPT (Codex)**: `~/.codex/auth.json` → ChatGPT Usage API
- **Antigravity (Gemini & 3P)**: `agy usage --json`

## MCP 서버 (`ai-usage-mcp`)
Claude Code, Codex CLI, Antigravity CLI에서 `get_ai_usage` 도구로 사용량을 직접 조회할 수 있습니다 (60초 캐시 공유).

```bash
# stdio MCP 서버 실행 (각 CLI가 자동 실행)
ai-usage-mcp
```
