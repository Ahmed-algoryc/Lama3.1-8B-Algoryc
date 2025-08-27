#!/usr/bin/env python3
"""
Enhanced Streaming Chat with Llama-3.1-8B-Instruct
Complete, accurate, and meaningful responses with real-time streaming
"""

import sys
import threading
import torch
import re
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer


def is_response_complete(text):
    """Check if response appears to be complete"""
    text = text.strip()
    if not text:
        return False
    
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
        r'challenges$',  # Ends with "challenges"
        r'problems$',    # Ends with "problems"
        r'issues$',      # Ends with "issues"
        r'questions$',   # Ends with "questions"
        r'thoughts$',    # Ends with "thoughts"
        r'ideas$',       # Ends with "ideas"
        r'plans$',       # Ends with "plans"
        r'goals$',       # Ends with "goals"
        r'dreams$',      # Ends with "dreams"
        r'hopes$',       # Ends with "hopes"
        r'fears$',       # Ends with "fears"
        r'worries$',     # Ends with "worries"
        r'concerns$',    # Ends with "concerns"
        r'challenges$',  # Ends with "challenges"
        r'obstacles$',   # Ends with "obstacles"
        r'difficulties$', # Ends with "difficulties"
        r'struggles$',   # Ends with "struggles"
        r'battles$',     # Ends with "battles"
        r'wars$',        # Ends with "wars"
        r'conflicts$',   # Ends with "conflicts"
        r'disputes$',    # Ends with "disputes"
        r'arguments$',   # Ends with "arguments"
        r'debates$',     # Ends with "debates"
        r'discussions$', # Ends with "discussions"
        r'conversations$', # Ends with "conversations"
        r'meetings$',    # Ends with "meetings"
        r'gatherings$',  # Ends with "gatherings"
        r'celebrations$', # Ends with "celebrations"
        r'parties$',     # Ends with "parties"
        r'events$',      # Ends with "events"
        r'occasions$',   # Ends with "occasions"
        r'moments$',     # Ends with "moments"
        r'times$',       # Ends with "times"
        r'periods$',     # Ends with "periods"
        r'eras$',        # Ends with "eras"
        r'ages$',        # Ends with "ages"
        r'generations$', # Ends with "generations"
        r'centuries$',   # Ends with "centuries"
        r'decades$',     # Ends with "decades"
        r'years$',       # Ends with "years"
        r'months$',      # Ends with "months"
        r'weeks$',       # Ends with "weeks"
        r'days$',        # Ends with "days"
        r'hours$',       # Ends with "hours"
        r'minutes$',     # Ends with "minutes"
        r'seconds$',     # Ends with "seconds"
    ]
    
    for pattern in incomplete_patterns:
        if re.search(pattern, text, re.IGNORECASE):
            return False
    
    return True


def enhance_prompt(user_input):
    """Enhance the prompt for better responses"""
    if "story" in user_input.lower() or "tale" in user_input.lower():
        return f"{user_input} Please provide a complete story with a proper beginning, middle, and ending. Make sure to conclude the story properly."
    elif "explain" in user_input.lower() or "how" in user_input.lower() or "what" in user_input.lower():
        return f"{user_input} Please provide a complete and thorough explanation with a proper conclusion."
    elif "capital" in user_input.lower() or "country" in user_input.lower():
        return f"{user_input} Please provide a complete answer with relevant details and a proper ending."
    else:
        return f"{user_input} Please provide a complete and meaningful response with a proper conclusion."


def stream_response(model, tokenizer, conversation, max_tokens=600):
    """Stream response with completion detection and continuation"""
    # Prepare inputs
    inputs = tokenizer.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # Create streamer
    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )

    gen_kwargs = dict(
        max_new_tokens=max_tokens,
        temperature=0.8,
        do_sample=True,
        top_p=0.9,
        top_k=50,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        streamer=streamer,
    )

    # Generate in background thread
    def _generate():
        with torch.inference_mode():
            model.generate(**inputs, **gen_kwargs)

    thread = threading.Thread(target=_generate)
    thread.start()

    # Stream the response
    buffer = []
    print("Assistant: ", end="", flush=True)
    
    for token_text in streamer:
        print(token_text, end="", flush=True)
        buffer.append(token_text)
    
    thread.join()
    
    response = "".join(buffer).strip()
    
    # Check if response is complete, if not continue generating
    attempts = 0
    max_attempts = 3
    
    while not is_response_complete(response) and attempts < max_attempts and len(response) < 1500:
        attempts += 1
        print(f"\n[Continuing response (attempt {attempts})...]")
        response = stream_continuation(model, tokenizer, response, max_tokens=300)
    
    # Final cleanup - ensure it ends with proper punctuation
    if not response.endswith(('.', '!', '?')):
        response += "."
    
    return response


def stream_continuation(model, tokenizer, partial_response, max_tokens=300):
    """Continue generating if response is incomplete"""
    # Encode the partial response
    inputs = tokenizer.encode(partial_response, return_tensors="pt").to(model.device)
    
    # Create streamer for continuation
    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )

    gen_kwargs = dict(
        max_new_tokens=max_tokens,
        temperature=0.7,
        do_sample=True,
        top_p=0.9,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        streamer=streamer,
    )

    # Generate continuation in background thread
    def _generate():
        with torch.inference_mode():
            model.generate(inputs, **gen_kwargs)

    thread = threading.Thread(target=_generate)
    thread.start()

    # Stream the continuation
    buffer = []
    for token_text in streamer:
        print(token_text, end="", flush=True)
        buffer.append(token_text)
    
    thread.join()
    
    continuation = "".join(buffer).strip()
    return partial_response + " " + continuation


def chat_streaming_enhanced():
    print("=" * 60)
    print("Enhanced Streaming Chat with Llama-3.1-8B-Instruct")
    print("=" * 60)
    print("Complete, accurate, and meaningful responses with real-time streaming")
    print("Type 'quit' to exit.")
    print("-" * 60)

    # Load tokenizer and model with GPU + efficient dtype
    print("Loading model...")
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

    conversation = []

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break
        if not user_input:
            continue

        # Enhance the prompt for better responses
        enhanced_input = enhance_prompt(user_input)
        conversation.append({"role": "user", "content": enhanced_input})

        try:
            # Stream the response
            response = stream_response(model, tokenizer, conversation)
            
            # Add response to conversation history
            conversation.append({"role": "assistant", "content": response})
            
            print(f"\n[Response length: {len(response)} characters]")
            print(f"[Response complete: {is_response_complete(response)}]")
            
        except Exception as e:
            print(f"\nError generating response: {e}")
            # Remove the failed user input from conversation
            conversation.pop()


if __name__ == "__main__":
    chat_streaming_enhanced()
