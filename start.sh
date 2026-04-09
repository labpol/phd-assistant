#!/bin/bash
set -e

# PhD Research Assistant — startup script

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# Load .env if present
if [ -f .env ]; then
  export $(grep -v '^#' .env | xargs)
fi

# Validate API key
if [ -z "$ANTHROPIC_API_KEY" ]; then
  echo ""
  echo "  ERROR: ANTHROPIC_API_KEY is not set."
  echo ""
  echo "  Option 1 — export in your shell:"
  echo "    export ANTHROPIC_API_KEY=sk-ant-..."
  echo ""
  echo "  Option 2 — create a .env file:"
  echo "    cp .env.example .env && nano .env"
  echo ""
  exit 1
fi

# Install dependencies if needed
if ! python3 -c "import fastapi" 2>/dev/null; then
  echo "Installing Python dependencies..."
  pip3 install -r requirements.txt
fi

PORT=${PORT:-8000}

echo ""
echo "  PhD Research Assistant"
echo "  ──────────────────────"
echo "  Open in browser: http://localhost:$PORT"
echo "  Press Ctrl+C to stop"
echo ""
python3 -m uvicorn app:app --host 0.0.0.0 --port "$PORT" --reload
