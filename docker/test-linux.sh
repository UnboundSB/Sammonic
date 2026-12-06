set -e
echo "=== starting the sidecar under real Linux ==="
docker rm -f sammonic-linux-test >/dev/null 2>&1 || true
docker run --rm -d --name sammonic-linux-test \
  -v "D:\hypno maker:/app" -w /app \
  -e SAMMONIC_ROOT=/app -e SAMMONIC_PORT=8765 -e SAMMONIC_HOST=0.0.0.0 \
  python:3.11-slim python3 /app/AI/sidecar_server.py >/dev/null

sleep 6

echo ""
echo "=== the container's log ==="
docker logs sammonic-linux-test 2>&1 | tail -5

echo ""
echo "=== /health ==="
docker exec sammonic-linux-test python3 -c "
import urllib.request, json
with urllib.request.urlopen('http://127.0.0.1:8765/health', timeout=10) as r:
    print(r.status, json.loads(r.read().decode()))
"

echo ""
echo "=== /lint (the stdlib-only route) ==="
docker exec sammonic-linux-test python3 -c "
import urllib.request, json
text = 'This is the first paragraph of a completely ordinary script, written long enough to satisfy the linter and to describe a calm induction. [sigh] Let the words settle.\n\nHere is the second paragraph, also long enough to pass, carrying the same feeling of slow deliberate descent into a comfortable focus that deepens with every measured breath. [chuckle] And a little more text.'
body = json.dumps({'text': text}).encode()
req = urllib.request.Request('http://127.0.0.1:8765/lint', data=body, headers={'Content-Type':'application/json'})
with urllib.request.urlopen(req, timeout=15) as r:
    d = json.loads(r.read().decode())
    print('status:', r.status, '| ok:', d['ok'], '| errors:', d['errors'])
"

echo ""
echo "=== /script with bad input (must be a clean 400, not a crash) ==="
docker exec sammonic-linux-test python3 -c "
import urllib.request, urllib.error, json
body = json.dumps({'minutes': -5}).encode()
req = urllib.request.Request('http://127.0.0.1:8765/script', data=body, headers={'Content-Type':'application/json'})
try:
    urllib.request.urlopen(req, timeout=15)
    print('FAIL: it accepted a negative duration')
except urllib.error.HTTPError as e:
    print('status:', e.code, '|', e.read().decode()[:120])
"

echo ""
echo "=== cleaning up ==="
docker rm -f sammonic-linux-test >/dev/null 2>&1 || true
echo "done"
