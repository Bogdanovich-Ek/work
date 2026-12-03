#!/usr/bin/env bash
# Great Decision: сервер + туннель serveo одной командой.
# Останавливает старые процессы, поднимает uvicorn на :8000 и пробрасывает serveo.
cd "$(dirname "$0")"

pkill -f "uvicorn main:app" 2>/dev/null
pkill -f "tunnel.sh" 2>/dev/null
sleep 1

nohup /home/ashen/work/.venv/bin/uvicorn main:app --host 127.0.0.1 --port 8000 > server.log 2>&1 &
echo "сервер стартует (модель грузится ~40 с)…"

nohup ./tunnel.sh > /dev/null 2>&1 &
sleep 12
cat serveo.url 2>/dev/null || echo "туннель ещё не поднялся, см. serveo.log"
