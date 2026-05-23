#!/usr/bin/env bash
# Run one or all of the four target queries with full tracing.
#
# Usage:
#   ./run.sh              # all four queries (A, B, C, D), with sleep between
#   ./run.sh A            # just query A
#   ./run.sh B
#   ./run.sh C            # both C runs back-to-back (state preserved between them)
#   ./run.sh D
#
# Per-query behavior:
#   - state/ and sandbox/ are wiped clean BEFORE the query (except between C run1 and C run2).
#   - Output streams to terminal AND to transcripts/query_<X>.txt (overwriting).
#   - SLEEP_BETWEEN seconds pause between queries (default 60s) so Gemini's
#     15 RPM has time to fully reset and we don't trip 503/rate-limit during the next query.
#
# Env overrides:
#   SLEEP_BETWEEN=30 ./run.sh   # cut the inter-query pause
#   SLEEP_BETWEEN=0  ./run.sh A # no pause (single query)

set -euo pipefail
cd "$(dirname "$0")"

SLEEP_BETWEEN="${SLEEP_BETWEEN:-15}"
TRANSCRIPTS=transcripts
mkdir -p "$TRANSCRIPTS"

Q_A='Fetch https://en.wikipedia.org/wiki/Claude_Shannon and tell me his birth date, death date, and three key contributions to information theory.'
Q_B='Find 3 family-friendly things to do in Tokyo this weekend. Check Saturday'"'"'s weather forecast there and tell me which one is most appropriate.'
Q_C1='My mom'"'"'s birthday is 15 May 2026. Remember that and give me a calendar reminder for two weeks before and on the day.'
Q_C2='When is mom'"'"'s birthday?'
Q_D='Search for '"'"'Python asyncio best practices'"'"', read the top 3 results, and give me a short numbered list of the advice they agree on.'

clean_state() {
    rm -rf state/ sandbox/
}

ensure_gateway() {
    if ! curl -sf http://localhost:8101/v1/routers >/dev/null 2>&1; then
        echo "ERROR: LLM Gateway V3 is not running on :8101." >&2
        echo "Start it first:  cd llm_gatewayV3 && ./run.sh" >&2
        exit 1
    fi
}

run_query() {
    local label="$1"      # e.g. "A", "C_run1"
    local query="$2"
    local transcript="$TRANSCRIPTS/query_${label}.txt"

    echo
    echo "================================================================"
    echo "  Query $label  ->  $transcript"
    echo "================================================================"
    # tee streams to terminal AND overwrites the transcript file from scratch.
    # 2>&1 captures the MCP server stderr (INFO/crawl4ai banners) too.
    uv run python agent6.py "$query" 2>&1 | tee "$transcript"
}

pause() {
    if (( SLEEP_BETWEEN > 0 )); then
        echo
        echo "[pause] sleeping ${SLEEP_BETWEEN}s before next query (rate-limit headroom)..."
        sleep "$SLEEP_BETWEEN"
    fi
}

run_A() { clean_state; run_query "A" "$Q_A"; }
run_B() { clean_state; run_query "B" "$Q_B"; }
run_C() {
    clean_state
    run_query "C_run1" "$Q_C1"
    pause
    # IMPORTANT: do NOT clean state between C runs — Run 2 needs Run 1's memory.json.
    run_query "C_run2" "$Q_C2"
}
run_D() { clean_state; run_query "D" "$Q_D"; }

ensure_gateway

case "${1:-all}" in
    A|a) run_A ;;
    B|b) run_B ;;
    C|c) run_C ;;
    D|d) run_D ;;
    all|ALL|"")
        run_A; pause
        run_B; pause
        run_C; pause
        run_D
        ;;
    *)
        echo "usage: $0 [A|B|C|D|all]" >&2
        exit 2
        ;;
esac

echo
echo "[done] transcripts written to $TRANSCRIPTS/"
ls -la "$TRANSCRIPTS"/
