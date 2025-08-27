#!/bin/bash

echo "🛑 Stopping Llama Chat App Services..."
echo "====================================="

# Stop Flask app
if tmux has-session -t llama-chat 2>/dev/null; then
    echo "🛑 Stopping Flask app..."
    tmux kill-session -t llama-chat
    echo "✅ Flask app stopped"
else
    echo "ℹ️  Flask app not running"
fi

# Stop ngrok tunnel
if tmux has-session -t ngrok-tunnel 2>/dev/null; then
    echo "🛑 Stopping ngrok tunnel..."
    tmux kill-session -t ngrok-tunnel
    echo "✅ Ngrok tunnel stopped"
else
    echo "ℹ️  Ngrok tunnel not running"
fi

# Stop cloudflare tunnel
if tmux has-session -t cloudflare-tunnel 2>/dev/null; then
    echo "🛑 Stopping Cloudflare tunnel..."
    tmux kill-session -t cloudflare-tunnel
    echo "✅ Cloudflare tunnel stopped"
else
    echo "ℹ️  Cloudflare tunnel not running"
fi

echo ""
echo "✅ All services stopped!"
echo ""
echo "📋 To restart:"
echo "   ./deploy.sh ngrok     - Start with public access"
echo "   ./deploy.sh local     - Start with local network access"
echo "   ./deploy.sh status    - Check status"



