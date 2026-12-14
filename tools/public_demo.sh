#!/usr/bin/env bash
# Expose the demo server to the internet so the GitHub Pages copy of the page can run it.
#
#   tools/public_demo.sh          # start server.py --public + a Cloudflare quick tunnel, publish the URL
#   tools/public_demo.sh stop     # stop both and tell the page the server is off
#   tools/public_demo.sh status
#
# A quick tunnel gets a new https://<random>.trycloudflare.com address every start, so
# the address is written to demo-server.json and pushed to main (Pages picks it up in ~1 min).
# Both processes are detached and keep running after this shell exits, but not across a reboot.
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=results/public_demo
PORT=${PORT:-8000}
CLOUDFLARED=${CLOUDFLARED:-$(command -v cloudflared || echo "$HOME/.local/bin/cloudflared")}
mkdir -p "$RUN"

publish() {  # $1 = URL or empty
  local url=$1 json
  json=$([ -n "$url" ] && printf '{"url": "%s"}\n' "$url" || printf '{"url": null}\n')
  [ "$(cat demo-server.json 2>/dev/null)" = "$json" ] && return
  printf '%s' "$json" > demo-server.json
  git commit -q -m "Demo server: ${url:-off}" -- demo-server.json
  git push -q origin HEAD:main
  echo "published demo-server.json -> ${url:-off}"
}

stop_procs() {
  for name in tunnel server; do
    if [ -f "$RUN/$name.pid" ] && kill -0 "$(cat "$RUN/$name.pid")" 2>/dev/null; then
      kill "$(cat "$RUN/$name.pid")" && echo "stopped $name"
    fi
    rm -f "$RUN/$name.pid"
  done
}

case "${1:-start}" in
  stop)
    stop_procs
    publish ""
    ;;
  status)
    for name in server tunnel; do
      if [ -f "$RUN/$name.pid" ] && kill -0 "$(cat "$RUN/$name.pid")" 2>/dev/null; then echo "$name: running"; else echo "$name: stopped"; fi
    done
    echo "demo-server.json: $(cat demo-server.json)"
    ;;
  start)
    stop_procs
    if ss -ltn "( sport = :$PORT )" | grep -q LISTEN; then
      echo "port $PORT is in use (another server.py?). Stop it first." >&2; exit 1
    fi
    setsid nohup .venv/bin/python -u server.py --public --port "$PORT" > "$RUN/server.log" 2>&1 < /dev/null &
    echo $! > "$RUN/server.pid"
    for _ in $(seq 60); do curl -sf "http://127.0.0.1:$PORT/api/health" > /dev/null && break; sleep 1; done
    curl -sf "http://127.0.0.1:$PORT/api/health" > /dev/null || { echo "server did not start, see $RUN/server.log" >&2; exit 1; }

    setsid nohup "$CLOUDFLARED" tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" > "$RUN/tunnel.log" 2>&1 < /dev/null &
    echo $! > "$RUN/tunnel.pid"
    url=""
    for _ in $(seq 60); do
      url=$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$RUN/tunnel.log" | head -1 || true)
      [ -n "$url" ] && break; sleep 1
    done
    [ -n "$url" ] || { echo "no tunnel URL, see $RUN/tunnel.log" >&2; exit 1; }
    for _ in $(seq 60); do curl -sf "$url/api/health" > /dev/null && break; sleep 2; done
    curl -sf "$url/api/health" > /dev/null || { echo "tunnel $url not reachable yet, see $RUN/tunnel.log" >&2; exit 1; }
    echo "public demo server: $url"
    publish "$url"
    ;;
  *) echo "usage: $0 [start|stop|status]" >&2; exit 2 ;;
esac
