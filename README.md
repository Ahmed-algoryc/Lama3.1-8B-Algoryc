# 🤖 Llama Chat App - Real-time Streaming Personality Chat

A Flask-based chat application powered by Llama-3.1-8B-Instruct with real-time streaming responses and customizable AI personalities.

## ✨ Features

- 🚀 **Real-time streaming** - Responses appear word by word
- 🎭 **Customizable personalities** - Create any AI character
- 🌐 **Public deployment** - Share with anyone worldwide
- 📱 **Responsive UI** - Works on desktop and mobile
- ⚡ **Fast responses** - Optimized for quick interactions
- 🎯 **Word limit control** - Precise response lengths

## 📋 Prerequisites

- Python 3.8+
- 8GB+ RAM (16GB recommended)
- NVIDIA GPU with 8GB+ VRAM (recommended)
- Internet connection for model download

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd llama31_8b
```

### 2. Create Virtual Environment
```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Linux/Mac:
source .venv/bin/activate
# On Windows:
.venv\Scripts\activate
```

### 3. Install Requirements
```bash
# Install PyTorch with CUDA support (if you have GPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install other requirements
pip install -r requirements.txt
```

### 4. Test Locally
```bash
# Start the Flask app
python app.py

# Open in browser: http://localhost:5000
```

## 🧪 Testing Guide

### Local Testing
1. **Start the app**: `python app.py`
2. **Open browser**: Navigate to `http://localhost:5000`
3. **Create personality**: Fill in the personality form
4. **Test responses**:
   - Small response: "Give me a small answer" (30-40 words)
   - Medium response: "Tell me something medium" (50-70 words)
   - Long response: "Tell me a long story" (70-100 words)

### Response Testing Checklist
- ✅ Responses stay within word limits
- ✅ No paragraph breaks (flowing text)
- ✅ No markdown formatting
- ✅ Complete sentences (no cut-offs)
- ✅ Real-time streaming works
- ✅ Personality stays consistent

## 🌐 Public Deployment

### Option 1: Cloudflare Tunnel (Recommended)
```bash
# Deploy with public access
./deploy_simple.sh cloudflare

# Your app will be available at: https://something-random.trycloudflare.com
```

### Option 2: Ngrok Tunnel
```bash
# Deploy with ngrok
./deploy_simple.sh ngrok

# Your app will be available at: https://something-random.ngrok.io
```

### Option 3: Local Network Only
```bash
# Deploy for local network access
./deploy_simple.sh local

# Your app will be available at: http://YOUR_IP:5000
```

## 📁 File Structure

```
llama31_8b/
├── app.py                 # Main Flask application
├── app_production.py      # Production-optimized version
├── personality_chat.html  # Frontend interface
├── deploy_simple.sh       # Deployment script
├── requirements.txt       # Python dependencies
├── README.md             # This file
└── .venv/                # Virtual environment
```

## 🔧 Configuration

### Response Length Settings
- **Small responses**: 30-40 words
- **Medium responses**: 50-70 words
- **Long responses**: 70-100 words

### Model Settings
- **Model**: Llama-3.1-8B-Instruct
- **Max tokens**: 200 (initial) + 80-100 (continuation)
- **Temperature**: 0.7 (balanced creativity)
- **Top-p**: 0.85 (focused sampling)

## 📊 Management Commands

### Check Status
```bash
./deploy_simple.sh status
```

### View Logs
```bash
# Flask app logs
tail -f flask.log

# Cloudflare tunnel logs
tail -f cloudflare.log

# Ngrok tunnel logs
tail -f ngrok.log
```

### Stop Services
```bash
./deploy_simple.sh stop
```

### Restart Services
```bash
# Stop first
./deploy_simple.sh stop

# Then restart
./deploy_simple.sh cloudflare
```

## 🛠️ Troubleshooting

### Common Issues

#### 1. Model Loading Issues
```bash
# Check GPU memory
nvidia-smi

# Check system memory
free -h

# Restart with more memory
python app.py
```

#### 2. Port Already in Use
```bash
# Find process using port 5000
sudo lsof -i :5000

# Kill the process
sudo kill -9 PID
```

#### 3. Deployment Issues
```bash
# Check if services are running
./deploy_simple.sh status

# Restart deployment
./deploy_simple.sh stop
./deploy_simple.sh cloudflare
```

#### 4. Response Quality Issues
- **Too long**: Check word limits in system prompt
- **Cut off**: Increase max_new_tokens in app.py
- **Formatting**: Check FORMATTING RULES in system prompt

### Performance Tips
- Use GPU for faster inference
- Close other applications to free memory
- Use production version for multiple users
- Monitor system resources during testing

## 🔒 Security Considerations

- ⚠️ **Public Access**: Anyone with the URL can use your app
- ⚠️ **Resource Usage**: Monitor CPU/GPU usage
- ⚠️ **Rate Limiting**: Consider adding limits for production
- ⚠️ **Model Access**: Ensure you have proper model licenses

## 📱 Usage Examples

### Creating Personalities
1. **Sherlock Holmes**: "Brilliant detective with sharp wit and deductive reasoning"
2. **Einstein**: "Genius physicist explaining complex concepts simply"
3. **Shakespeare**: "Poetic bard speaking in iambic pentameter"
4. **Custom**: Create any character you want!

### Testing Commands
- "Tell me a short joke" (small response)
- "Explain quantum physics" (medium response)
- "Tell me a long adventure story" (long response)
- "What's your personality like?" (character test)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

If you encounter issues:
1. Check the troubleshooting section
2. Review the logs: `tail -f flask.log`
3. Verify status: `./deploy_simple.sh status`
4. Restart services: `./deploy_simple.sh stop && ./deploy_simple.sh cloudflare`

## 🎉 Success!

Your Llama chat app is now ready for testing and deployment! Share the public URL with anyone to test your amazing real-time streaming chat application.

---

**Happy Chatting! 🚀**
