#!/bin/bash

echo "🚀 Llama Chat App Deployment Script"
echo "=================================="
echo ""

# Function to check if command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Function to install jq if not present
install_jq() {
    if ! command_exists jq; then
        echo "📥 Installing jq..."
        sudo apt update && sudo apt install -y jq
    fi
}

# Function to setup ngrok
setup_ngrok() {
    echo "🌐 Setting up Ngrok for public access..."
    
    if ! command_exists ngrok; then
        echo "📥 Installing ngrok..."
        curl -s https://ngrok-agent.s3.amazonaws.com/ngrok.asc | sudo tee /etc/apt/trusted.gpg.d/ngrok.asc >/dev/null
        echo "deb https://ngrok-agent.s3.amazonaws.com buster main" | sudo tee /etc/apt/sources.list.d/ngrok.list
        sudo apt update && sudo apt install -y ngrok
    fi
    
    # Check if ngrok is authenticated
    if ! ngrok config check >/dev/null 2>&1; then
        echo "⚠️  Ngrok needs authentication for persistent URLs"
        echo "   Run: ngrok config add-authtoken YOUR_TOKEN"
        echo "   Get your token from: https://dashboard.ngrok.com/get-started/your-authtoken"
        echo ""
        echo "   For now, using free ngrok (URL will change each time)..."
    fi
    
    # Start Flask app in tmux
    echo "🔧 Starting Flask app in tmux session..."
    tmux kill-session -t llama-chat 2>/dev/null || true
    tmux new-session -d -s llama-chat "cd /root/Projects/llama31_8b && source .venv/bin/activate && python app_production.py"
    
    echo "⏳ Waiting for Flask app to start..."
    sleep 15
    
    # Start ngrok tunnel
    echo "🌐 Starting ngrok tunnel..."
    tmux kill-session -t ngrok-tunnel 2>/dev/null || true
    tmux new-session -d -s ngrok-tunnel "ngrok http 5000"
    
    echo "⏳ Waiting for ngrok to start..."
    sleep 8
    
    # Get public URL
    install_jq
    PUBLIC_URL=$(curl -s http://localhost:4040/api/tunnels 2>/dev/null | jq -r '.tunnels[0].public_url' 2>/dev/null)
    
    if [ "$PUBLIC_URL" != "null" ] && [ -n "$PUBLIC_URL" ]; then
        echo "✅ Success! Your app is now publicly accessible!"
        echo "🌍 Public URL: $PUBLIC_URL"
        echo ""
        echo "📋 Management Commands:"
        echo "   View Flask app logs: tmux attach -t llama-chat"
        echo "   View ngrok tunnel: tmux attach -t ngrok-tunnel"
        echo "   Detach from session: Ctrl+B, then D"
        echo "   Stop everything: ./stop.sh"
        echo ""
        echo "🔗 Share this URL with anyone to test your app!"
    else
        echo "❌ Failed to get public URL. Check ngrok status manually:"
        echo "   tmux attach -t ngrok-tunnel"
    fi
}

# Function to setup local network access
setup_local_network() {
    echo "🏠 Setting up local network access..."
    
    # Get local IP
    LOCAL_IP=$(hostname -I | awk '{print $1}')
    
    # Start Flask app
    echo "🔧 Starting Flask app..."
    tmux kill-session -t llama-chat 2>/dev/null || true
    tmux new-session -d -s llama-chat "cd /root/Projects/llama31_8b && source .venv/bin/activate && python app_production.py"
    
    echo "⏳ Waiting for app to start..."
    sleep 15
    
    echo "✅ Success! Your app is accessible on your local network!"
    echo "🌐 Local URL: http://$LOCAL_IP:5000"
    echo ""
    echo "📋 Anyone on your local network can access:"
    echo "   http://$LOCAL_IP:5000"
    echo ""
    echo "📋 Management Commands:"
    echo "   View logs: tmux attach -t llama-chat"
    echo "   Stop app: tmux kill-session -t llama-chat"
}

# Function to setup cloudflare tunnel (alternative to ngrok)
setup_cloudflare() {
    echo "☁️  Setting up Cloudflare Tunnel..."
    
    if ! command_exists cloudflared; then
        echo "📥 Installing cloudflared..."
        wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb
        sudo dpkg -i cloudflared-linux-amd64.deb
        rm cloudflared-linux-amd64.deb
    fi
    
    # Start Flask app
    echo "🔧 Starting Flask app..."
    tmux kill-session -t llama-chat 2>/dev/null || true
    tmux new-session -d -s llama-chat "cd /root/Projects/llama31_8b && source .venv/bin/activate && python app_production.py"
    
    echo "⏳ Waiting for app to start..."
    sleep 15
    
    # Start cloudflare tunnel
    echo "☁️  Starting Cloudflare tunnel..."
    tmux kill-session -t cloudflare-tunnel 2>/dev/null || true
    tmux new-session -d -s cloudflare-tunnel "cloudflared tunnel --url http://localhost:5000"
    
    echo "✅ Cloudflare tunnel started!"
    echo "📋 View tunnel logs: tmux attach -t cloudflare-tunnel"
    echo "📋 The tunnel URL will be displayed in the logs above"
}

# Function to show status
show_status() {
    echo "📊 Current Status:"
    echo "=================="
    
    if tmux has-session -t llama-chat 2>/dev/null; then
        echo "✅ Flask app: Running (tmux session: llama-chat)"
    else
        echo "❌ Flask app: Not running"
    fi
    
    if tmux has-session -t ngrok-tunnel 2>/dev/null; then
        echo "✅ Ngrok tunnel: Running (tmux session: ngrok-tunnel)"
        install_jq
        PUBLIC_URL=$(curl -s http://localhost:4040/api/tunnels 2>/dev/null | jq -r '.tunnels[0].public_url' 2>/dev/null)
        if [ "$PUBLIC_URL" != "null" ] && [ -n "$PUBLIC_URL" ]; then
            echo "🌍 Public URL: $PUBLIC_URL"
        fi
    else
        echo "❌ Ngrok tunnel: Not running"
    fi
    
    if tmux has-session -t cloudflare-tunnel 2>/dev/null; then
        echo "✅ Cloudflare tunnel: Running (tmux session: cloudflare-tunnel)"
    else
        echo "❌ Cloudflare tunnel: Not running"
    fi
    
    echo ""
    echo "📋 Available commands:"
    echo "   ./deploy.sh ngrok     - Setup public access with ngrok"
    echo "   ./deploy.sh local     - Setup local network access"
    echo "   ./deploy.sh cloudflare - Setup Cloudflare tunnel"
    echo "   ./deploy.sh status    - Show current status"
    echo "   ./stop.sh             - Stop all services"
}

# Main script logic
case "${1:-}" in
    "ngrok")
        setup_ngrok
        ;;
    "local")
        setup_local_network
        ;;
    "cloudflare")
        setup_cloudflare
        ;;
    "status")
        show_status
        ;;
    *)
        echo "Usage: $0 {ngrok|local|cloudflare|status}"
        echo ""
        echo "Options:"
        echo "  ngrok      - Setup public access with ngrok (recommended)"
        echo "  local      - Setup local network access only"
        echo "  cloudflare - Setup Cloudflare tunnel (alternative to ngrok)"
        echo "  status     - Show current status"
        echo ""
        echo "Recommended: ./deploy.sh ngrok"
        ;;
esac



