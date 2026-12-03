#!/usr/bin/env bash
# Watchdog туннеля serveo: пересоздаёт ssh при разрыве.
# Текущий URL пишется в serveo.url (может меняться при переподключении —
# для постоянного имени нужен ssh-ключ в console.serveo.net).
cd "$(dirname "$0")"
while true; do
  ssh -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
      -o ExitOnForwardFailure=yes -R great-decision:80:localhost:8000 serveo.net 2>&1 | \
    while read -r line; do
      url=$(echo "$line" | grep -o "https://[a-z0-9.-]*serveousercontent.com" || true)
      [ -n "$url" ] && echo "$url" > serveo.url
    done
  echo "$(date '+%H:%M:%S') туннель упал, переподключение через 5 с…" >> serveo.log
  sleep 5
done
