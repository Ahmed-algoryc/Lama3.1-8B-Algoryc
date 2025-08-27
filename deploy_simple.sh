#!/bin/bash

echo "🚀 Simple Llama Chat App Deployment"
echo "=================================="
echo ""

# Function to check if command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Function to install cloudflared
install_cloudflared() {
    if ! command_exists cloudflared; then
        echo "📥 Installing cloudflared..."
        wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
        chmod +x cloudflared-linux-amd64
        mv cloudflared-linux-amd64 /usr/local/bin/cloudflared
        echo "✅ cloudflared installed"
    fi
}

# Function to setup cloudflare tunnel
setup_cloudflare() {
    echo "☁️  Setting up Cloudflare Tunnel..."
    
    # Install cloudflared
    install_cloudflared
    
    # Start Flask app in background
    echo "🔧 Starting Flask app in background..."
    cd /root/Projects/llama31_8b
    source .venv/bin/activate
    nohup python app_production.py > flask.log 2>&1 &
    FLASK_PID=$!
    
    echo "⏳ Waiting for Flask app to start..."
    sleep 15
    
    # Check if Flask is running
    if curl -s http://localhost:5000/health >/dev/null; then
        echo "✅ Flask app is running (PID: $FLASK_PID)"
    else
        echo "❌ Flask app failed to start. Check flask.log"
        return 1
    fi
    
    # Start cloudflare tunnel
    echo "☁️  Starting Cloudflare tunnel..."
    nohup cloudflared tunnel --url http://localhost:5000 > cloudflare.log 2>&1 &
    CLOUDFLARE_PID=$!
    
    echo "⏳ Waiting for tunnel to establish..."
    sleep 10
    
    # Show the tunnel URL
    echo "✅ Cloudflare tunnel started (PID: $CLOUDFLARE_PID)"
    echo ""
    echo "📋 Tunnel URL will appear in the logs below:"
    echo "   (Look for 'https://something-random.trycloudflare.com')"
    echo ""
    echo "📋 To view logs:"
    echo "   Flask logs: tail -f flask.log"
    echo "   Cloudflare logs: tail -f cloudflare.log"
    echo ""
    echo "📋 To stop everything:"
    echo "   kill $FLASK_PID $CLOUDFLARE_PID"
    echo ""
    echo "🔍 Checking tunnel status..."
    sleep 5
    tail -n 20 cloudflare.log
}

# Function to setup ngrok (alternative)
setup_ngrok() {
    echo "🌐 Setting up Ngrok..."
    
    # Install ngrok
    if ! command_exists ngrok; then
        echo "📥 Installing ngrok..."
        wget -q https://bin.equinox.io/c/bNyj1mQVY4c/ngrok-v3-stable-linux-amd64.tgz
        tar -xzf ngrok-v3-stable-linux-amd64.tgz
        mv ngrok /usr/local/bin/
        rm ngrok-v3-stable-linux-amd64.tgz
        echo "✅ ngrok installed"
    fi
    
    # Start Flask app in background
    echo "🔧 Starting Flask app in background..."
    cd /root/Projects/llama31_8b
    source .venv/bin/activate
    nohup python app_production.py > flask.log 2>&1 &
    FLASK_PID=$!
    
    echo "⏳ Waiting for Flask app to start..."
    sleep 15
    
    # Start ngrok tunnel
    echo "🌐 Starting ngrok tunnel..."
    nohup ngrok http 5000 > ngrok.log 2>&1 &
    NGROK_PID=$!
    
    echo "⏳ Waiting for ngrok to start..."
    sleep 8
    
    # Get public URL
    if command_exists jq; then
        PUBLIC_URL=$(curl -s http://localhost:4040/api/tunnels 2>/dev/null | jq -r '.tunnels[0].public_url' 2>/dev/null)
        if [ "$PUBLIC_URL" != "null" ] && [ -n "$PUBLIC_URL" ]; then
            echo "✅ Success! Your app is publicly accessible!"
            echo "🌍 Public URL: $PUBLIC_URL"
        else
            echo "⚠️  Could not get public URL automatically"
            echo "📋 Check ngrok logs: tail -f ngrok.log"
        fi
    else
        echo "📋 Check ngrok logs for the public URL:"
        echo "   tail -f ngrok.log"
    fi
    
    echo ""
    echo "📋 To view logs:"
    echo "   Flask logs: tail -f flask.log"
    echo "   Ngrok logs: tail -f ngrok.log"
    echo ""
    echo "📋 To stop everything:"
    echo "   kill $FLASK_PID $NGROK_PID"
}

# Function to show status
show_status() {
    echo "📊 Current Status:"
    echo "=================="
    
    # Check Flask
    if pgrep -f "python app_production.py" >/dev/null; then
        echo "✅ Flask app: Running"
        if curl -s http://localhost:5000/health >/dev/null; then
            echo "✅ Health check: OK"
        else
            echo "⚠️  Health check: Failed"
        fi
    else
        echo "❌ Flask app: Not running"
    fi
    
    # Check cloudflare
    if pgrep cloudflared >/dev/null; then
        echo "✅ Cloudflare tunnel: Running"
        echo "📋 Check logs: tail -f cloudflare.log"
    else
        echo "❌ Cloudflare tunnel: Not running"
    fi
    
    # Check ngrok
    if pgrep ngrok >/dev/null; then
        echo "✅ Ngrok tunnel: Running"
        echo "📋 Check logs: tail -f ngrok.log"
    else
        echo "❌ Ngrok tunnel: Not running"
    fi
}

# Function to stop all services
stop_all() {
    echo "🛑 Stopping all services..."
    
    # Stop Flask
    pkill -f "python app_production.py"
    echo "✅ Flask app stopped"
    
    # Stop cloudflare
    pkill cloudflared
    echo "✅ Cloudflare tunnel stopped"
    
    # Stop ngrok
    pkill ngrok
    echo "✅ Ngrok tunnel stopped"
    
    echo "✅ All services stopped!"
}

# Main script logic
case "${1:-}" in
    "cloudflare")
        setup_cloudflare
        ;;
    "ngrok")
        setup_ngrok
        ;;
    "status")
        show_status
        ;;
    "stop")
        stop_all
        ;;
    *)
        echo "Usage: $0 {cloudflare|ngrok|status|stop}"
        echo ""
        echo "Options:"
        echo "  cloudflare - Setup Cloudflare tunnel (recommended)"
        echo "  ngrok      - Setup ngrok tunnel"
        echo "  status     - Show current status"
        echo "  stop       - Stop all services"
        echo ""
        echo "Recommended: $0 cloudflare"
        ;;
esac

