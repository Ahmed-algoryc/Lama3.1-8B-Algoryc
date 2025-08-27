#!/bin/bash

echo "🚀 Setting up public access for your Llama Chat App..."

# Check if ngrok is installed
if ! command -v ngrok &> /dev/null; then
    echo "📥 Installing ngrok..."
    curl -s https://ngrok-agent.s3.amazonaws.com/ngrok.asc | sudo tee /etc/apt/trusted.gpg.d/ngrok.asc >/dev/null
    echo "deb https://ngrok-agent.s3.amazonaws.com buster main" | sudo tee /etc/apt/sources.list.d/ngrok.list
    sudo apt update && sudo apt install ngrok
fi

echo "🔧 Starting your Flask app in tmux..."
# Create a new tmux session for the Flask app
tmux new-session -d -s llama-chat 'cd /root/Projects/llama31_8b && source .venv/bin/activate && python app.py'

echo "⏳ Waiting for Flask app to start..."
sleep 10

echo "🌐 Starting ngrok tunnel..."
# Create another tmux session for ngrok
tmux new-session -d -s ngrok-tunnel 'ngrok http 5000'

echo "⏳ Waiting for ngrok to start..."
sleep 5

# Get the public URL
PUBLIC_URL=$(curl -s http://localhost:4040/api/tunnels | jq -r '.tunnels[0].public_url')

if [ "$PUBLIC_URL" != "null" ] && [ -n "$PUBLIC_URL" ]; then
    echo "✅ Your app is now publicly accessible!"
    echo "🌍 Public URL: $PUBLIC_URL"
    echo ""
    echo "📋 To manage your sessions:"
    echo "   - View Flask app: tmux attach -t llama-chat"
    echo "   - View ngrok tunnel: tmux attach -t ngrok-tunnel"
    echo "   - Detach from session: Ctrl+B, then D"
    echo ""
    echo "🛑 To stop everything:"
    echo "   tmux kill-session -t llama-chat"
    echo "   tmux kill-session -t ngrok-tunnel"
else
    echo "❌ Failed to get public URL. Please check ngrok status manually."
fi



