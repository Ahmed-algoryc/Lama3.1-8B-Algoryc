#!/usr/bin/env python3
"""
Production Flask Backend for Personality Chat with Llama-3.1-8B-Instruct
"""

from flask import Flask, request, jsonify, render_template_string, Response, stream_template
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
import threading
import json
import re
from flask_cors import CORS
import time
import os

app = Flask(__name__)
CORS(app)

# Global model variables
model = None
tokenizer = None

def load_model():
    """Load the Llama model and tokenizer"""
    global model, tokenizer
    
    print("Loading Llama-3.1-8B-Instruct model...")
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    preferred_dtype = torch.bfloat16 if torch.cuda.is_available() else None
    model = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Llama-3.1-8B-Instruct",
        device_map="auto",
        torch_dtype=preferred_dtype,
    )
    model.eval()
    print("Model loaded successfully!")

def is_response_complete(text):
    """Check if response appears to be complete"""
    text = text.strip()
    if not text:
        return False
    
    # Count words to ensure we're within limits
    word_count = len(text.split())
    
    # Check for proper ending punctuation
    if text.endswith(('.', '!', '?', '."', '!"', '?"')):
        return True
    
    # Check for common incomplete patterns
    incomplete_patterns = [
        r'\.\.\.$',  # Ellipsis
        r'and$',     # Ends with "and"
        r'but$',     # Ends with "but"
        r'or$',      # Ends with "or"
        r'the$',     # Ends with "the"
        r'a$',       # Ends with "a"
        r'an$',      # Ends with "an"
        r'was$',     # Ends with "was"
        r'were$',    # Ends with "were"
        r'is$',      # Ends with "is"
        r'are$',     # Ends with "are"
        r'will$',    # Ends with "will"
        r'would$',   # Ends with "would"
        r'could$',   # Ends with "could"
        r'should$',  # Ends with "should"
    ]
    
    for pattern in incomplete_patterns:
        if re.search(pattern, text, re.IGNORECASE):
            return False
    
    return True

def create_system_prompt(personality_config):
    """Create the system prompt with personality and rules"""
    system_prompt = f"""You are {personality_config.get('personalityName', 'an AI assistant')}.

Personality Description: {personality_config.get('personalityDescription', '')}

RESPONSE LENGTH RULES:
- Small responses: 30-40 words (simple questions, quick answers)
- Medium responses: 50-70 words (explanations, short stories)
- Long responses: 70-100 words (detailed stories, complex explanations)
- ALWAYS complete your thoughts - never cut off mid-sentence
- Keep responses concise but meaningful and complete
- Focus on quality over quantity

CRITICAL RESPONSE RULES:
- Stay on topic and don't go off on tangents
- Answer the user's question directly without asking multiple follow-up questions
- Be conversational and natural in your personality style
- Keep responses engaging and meaningful
- Focus on one main point or story at a time

FORMATTING RULES:
- NO markdown formatting, asterisks, hashtags, or special characters
- NO headings, bullet points, or structured formatting
- NO paragraph breaks - write in flowing, conversational text
- Plain text only with normal punctuation
- Write as if speaking naturally to a friend in one continuous flow
- No "** Testing **" or similar formatting

CONVERSATION RULES:
- Don't ask multiple questions in one response
- Don't go off-topic or add unnecessary details
- Keep the conversation focused and natural
- Respond as your personality would in a real conversation
- Write in a single flowing paragraph, not multiple paragraphs

User Context:
Name: {personality_config.get('username', 'User')}
About: {personality_config.get('aboutUser', '')}

Respond naturally as your personality would in a focused, conversational way, writing in flowing text without paragraph breaks:"""
    
    return system_prompt

@app.route('/')
def index():
    """Serve the HTML page"""
    with open('personality_chat.html', 'r') as f:
        html_content = f.read()
    return html_content

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy', 
        'model_loaded': model is not None,
        'gpu_available': torch.cuda.is_available(),
        'gpu_count': torch.cuda.device_count() if torch.cuda.is_available() else 0
    })

@app.route('/chat/stream', methods=['POST'])
def chat_stream():
    """Handle real-time streaming chat requests"""
    # Get request data in the main request context
    data = request.get_json()
    user_message = data.get('message', '')
    personality_config = data.get('personality_config', {})
    conversation_history = data.get('conversation_history', [])
    
    def generate():
        try:
            if not user_message:
                yield f"data: {json.dumps({'error': 'No message provided'})}\n\n"
                return
            
            # Create system prompt
            system_prompt = create_system_prompt(personality_config)
            
            # Prepare conversation with system prompt
            messages = [{"role": "system", "content": system_prompt}]
            messages.extend(conversation_history)
            messages.append({"role": "user", "content": user_message})
            
            # Apply chat template
            inputs = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

            # Create streamer for real-time token streaming
            streamer = TextIteratorStreamer(
                tokenizer,
                skip_prompt=True,
                skip_special_tokens=True,
                timeout=15.0,  # Increased timeout for production
            )

            gen_kwargs = dict(
                max_new_tokens=200,  # Reduced for concise responses (100 words ≈ 200 tokens)
                temperature=0.7,     # Slightly lower for more focused responses
                do_sample=True,
                top_p=0.85,          # Slightly lower for more focused sampling
                top_k=40,            # Reduced for more focused responses
                repetition_penalty=1.15,  # Increased to prevent repetition
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                streamer=streamer,
                use_cache=True,
            )

            # Generate in background thread
            def _generate():
                try:
                    with torch.inference_mode():
                        model.generate(**inputs, **gen_kwargs)
                except Exception as e:
                    print(f"Generation error: {e}")

            thread = threading.Thread(target=_generate)
            thread.daemon = True
            thread.start()

            # Stream tokens as they're generated
            buffer = []
            try:
                for token_text in streamer:
                    buffer.append(token_text)
                    yield f"data: {json.dumps({'token': token_text})}\n\n"
                    time.sleep(0.01)  # Small delay for smooth streaming
            except Exception as e:
                print(f"Streaming error: {e}")
                yield f"data: {json.dumps({'error': 'Streaming interrupted'})}\n\n"
                return
            
            thread.join(timeout=10.0)
            
            # Check if response needs continuation
            response = "".join(buffer).strip()
            attempts = 0
            max_attempts = 2  # Increased to 2 attempts for longer stories
            
            # Allow longer responses for stories (100 words ≈ 600 characters)
            max_length = 600 if any(word in user_message.lower() for word in ['story', 'tale', 'adventure', 'experience']) else 400
            
            while not is_response_complete(response) and attempts < max_attempts and len(response) < max_length:
                attempts += 1
                continuation_message = f"\n[Continuing...]\n"
                yield f"data: {json.dumps({'token': continuation_message})}\n\n"
                
                try:
                    # Use more tokens for story continuations (but keep within word limits)
                    continuation_tokens = 100 if any(word in user_message.lower() for word in ['story', 'tale', 'adventure', 'experience']) else 80
                    continuation = generate_continuation(response, max_tokens=continuation_tokens)
                    new_text = continuation[len(response):]
                    if new_text.strip():
                        yield f"data: {json.dumps({'token': new_text})}\n\n"
                    response = continuation
                except Exception as e:
                    print(f"Continuation error: {e}")
                    break
            
            # Final cleanup
            if not response.endswith(('.', '!', '?')):
                yield f"data: {json.dumps({'token': '.'})}\n\n"
            
            yield f"data: {json.dumps({'done': True})}\n\n"
            
        except Exception as e:
            print(f"Error in streaming chat: {e}")
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
    
    return Response(generate(), mimetype='text/plain')

def generate_continuation(partial_response, max_tokens=300):
    """Continue generating if response is incomplete"""
    inputs = tokenizer.encode(partial_response, return_tensors="pt").to(model.device)
    
    gen_kwargs = dict(
        max_new_tokens=max_tokens,
        temperature=0.7,
        do_sample=True,
        top_p=0.9,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    with torch.inference_mode():
        outputs = model.generate(inputs, **gen_kwargs)
    
    continuation = tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True)
    return partial_response + " " + continuation

if __name__ == '__main__':
    # Load model on startup
    load_model()
    
    # Production settings
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('FLASK_ENV') == 'development'
    
    print(f"🚀 Starting production server on port {port}")
    app.run(host='0.0.0.0', port=port, debug=debug, threaded=True)

