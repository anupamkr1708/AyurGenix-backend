#!/usr/bin/env bash

set -u

BASE_URL="${BASE_URL:-http://localhost:8000}"
TEST_EMAIL="${TEST_EMAIL:-ayurgenix_curl_test@example.com}"
TEST_PASSWORD="${TEST_PASSWORD:-Test@12345}"
CHAT_QUERY="${CHAT_QUERY:-What is pitta dosha?}"
FOLLOWUP_QUERY="${FOLLOWUP_QUERY:-Which foods help balance pitta?}"

PASSED=0
FAILED=0
TOKEN=""
CONVERSATION_ID=""

if command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
elif [ -x "./venv/bin/python" ]; then
  PYTHON_BIN="./venv/bin/python"
else
  PYTHON_BIN=""
fi

if ! command -v curl >/dev/null 2>&1; then
  printf 'curl is required to run this test script.\n'
  exit 1
fi

if [ -z "$PYTHON_BIN" ]; then
  printf 'python3 or ./venv/bin/python is required to parse JSON responses.\n'
  exit 1
fi

print_header() {
  printf '\n============================================================\n'
  printf '%s\n' "$1"
  printf '============================================================\n'
}

extract_json_field() {
  field="$1"

  "$PYTHON_BIN" -c '
import json
import sys

field = sys.argv[1]
try:
    data = json.load(sys.stdin)
except Exception:
    print("")
    raise SystemExit(0)

value = data
for part in field.split("."):
    if isinstance(value, dict):
        value = value.get(part)
    else:
        value = None
        break

print("" if value is None else value)
' "$field"
}

run_request() {
  name="$1"
  expected_status="$2"
  shift 2

  print_header "$name"

  tmp_body="$(mktemp)"
  status="$(
    curl -sS -o "$tmp_body" -w "%{http_code}" "$@"
  )"

  body="$(cat "$tmp_body")"
  rm -f "$tmp_body"

  printf 'HTTP Status: %s\n' "$status"
  printf 'Response:\n%s\n' "$body"

  if [ "$status" = "$expected_status" ]; then
    printf 'Result: PASS\n'
    PASSED=$((PASSED + 1))
  else
    printf 'Result: FAIL (expected %s)\n' "$expected_status"
    FAILED=$((FAILED + 1))
  fi

  LAST_STATUS="$status"
  LAST_BODY="$body"
}

require_token() {
  if [ -z "$TOKEN" ]; then
    printf '\nNo auth token available. Cannot continue protected-route tests.\n'
    exit 1
  fi
}

print_header "AyurGenix Backend cURL Test Suite"
printf 'BASE_URL=%s\n' "$BASE_URL"
printf 'TEST_EMAIL=%s\n' "$TEST_EMAIL"

run_request \
  "1. Root service metadata" \
  "200" \
  -X GET "$BASE_URL/"

run_request \
  "2. Health check" \
  "200" \
  -X GET "$BASE_URL/health"

run_request \
  "3. OpenAPI schema" \
  "200" \
  -X GET "$BASE_URL/openapi.json"

run_request \
  "4. Signup test user (200 for new user, 400 if already exists is acceptable)" \
  "200" \
  -X POST "$BASE_URL/auth/signup" \
  -H "Content-Type: application/json" \
  -d "{
    \"email\": \"$TEST_EMAIL\",
    \"password\": \"$TEST_PASSWORD\"
  }"

if [ "$LAST_STATUS" = "400" ]; then
  printf 'Signup returned 400, probably because the test user already exists. Treating this as OK and continuing with login.\n'
  FAILED=$((FAILED - 1))
  PASSED=$((PASSED + 1))
fi

run_request \
  "5. Login test user" \
  "200" \
  -X POST "$BASE_URL/auth/login" \
  -H "Content-Type: application/json" \
  -d "{
    \"email\": \"$TEST_EMAIL\",
    \"password\": \"$TEST_PASSWORD\"
  }"

TOKEN="$(printf '%s' "$LAST_BODY" | extract_json_field "access_token")"

if [ -z "$TOKEN" ]; then
  printf '\nCould not extract access_token from login response.\n'
  exit 1
fi

printf '\nExtracted token: %s...\n' "$(printf '%s' "$TOKEN" | cut -c 1-24)"

require_token

run_request \
  "6. Current user /me" \
  "200" \
  -X GET "$BASE_URL/me" \
  -H "Authorization: Bearer $TOKEN"

run_request \
  "7. Usage before chat" \
  "200" \
  -X GET "$BASE_URL/usage/me" \
  -H "Authorization: Bearer $TOKEN"

run_request \
  "8. Protected route without token should fail" \
  "401" \
  -X GET "$BASE_URL/me"

run_request \
  "9. Protected route with invalid token should fail" \
  "401" \
  -X GET "$BASE_URL/me" \
  -H "Authorization: Bearer invalid.token.value"

run_request \
  "10. Chat normal Ayurvedic query" \
  "200" \
  -X POST "$BASE_URL/chat/" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d "{
    \"query\": \"$CHAT_QUERY\"
  }"

CONVERSATION_ID="$(printf '%s' "$LAST_BODY" | extract_json_field "conversation_id")"

if [ -n "$CONVERSATION_ID" ]; then
  printf '\nExtracted conversation_id: %s\n' "$CONVERSATION_ID"
else
  printf '\nNo conversation_id extracted from chat response. Follow-up tests using conversation ID will be skipped.\n'
fi

run_request \
  "11. Chat empty query should fail validation" \
  "422" \
  -X POST "$BASE_URL/chat/" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "query": ""
  }'

run_request \
  "12. Chat whitespace-only query should fail" \
  "400" \
  -X POST "$BASE_URL/chat/" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "     "
  }'

run_request \
  "13. Chat missing query should fail validation" \
  "422" \
  -X POST "$BASE_URL/chat/" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{}'

run_request \
  "14. Chat query too long should fail validation" \
  "422" \
  -X POST "$BASE_URL/chat/" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d "$("$PYTHON_BIN" -c 'import json; print(json.dumps({"query": "a" * 4001}))')"

if [ -n "$CONVERSATION_ID" ]; then
  run_request \
    "15. Follow-up chat using existing conversation_id" \
    "200" \
    -X POST "$BASE_URL/chat/" \
    -H "Authorization: Bearer $TOKEN" \
    -H "Content-Type: application/json" \
    -d "{
      \"conversation_id\": \"$CONVERSATION_ID\",
      \"query\": \"$FOLLOWUP_QUERY\"
    }"

  run_request \
    "16. Fetch messages for conversation" \
    "200" \
    -X GET "$BASE_URL/chat/conversation/$CONVERSATION_ID" \
    -H "Authorization: Bearer $TOKEN"
fi

run_request \
  "17. Fetch conversations list" \
  "200" \
  -X GET "$BASE_URL/chat/conversations" \
  -H "Authorization: Bearer $TOKEN"

run_request \
  "18. Unknown conversation should return 404" \
  "404" \
  -X GET "$BASE_URL/chat/conversation/00000000-0000-0000-0000-000000000000" \
  -H "Authorization: Bearer $TOKEN"

run_request \
  "19. Streaming chat normal query" \
  "200" \
  -X POST "$BASE_URL/chat/stream" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Give one short Ayurvedic sleep tip."
  }'

run_request \
  "20. Streaming chat empty query should fail" \
  "400" \
  -X POST "$BASE_URL/chat/stream" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "query": ""
  }'

run_request \
  "21. Usage after chat" \
  "200" \
  -X GET "$BASE_URL/usage/me" \
  -H "Authorization: Bearer $TOKEN"

run_request \
  "22. Public stats" \
  "200" \
  -X GET "$BASE_URL/stats"

run_request \
  "23. Admin stats" \
  "200" \
  -X GET "$BASE_URL/admin/stats"

print_header "Summary"
printf 'Passed: %s\n' "$PASSED"
printf 'Failed: %s\n' "$FAILED"

if [ "$FAILED" -eq 0 ]; then
  printf 'All tests passed.\n'
  exit 0
fi

printf 'Some tests failed. Review the responses above.\n'
exit 1
