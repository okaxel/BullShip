#!/bin/bash
set -e

# Always run 'docker compose down' when the script exits (even on failure)
trap "docker compose down" EXIT

docker compose up -d --build
sleep 3

curl -f http://localhost:8000/ > /dev/null
curl -f http://localhost:8000/health > /dev/null

echo "✅ Docker smoke test passed!"