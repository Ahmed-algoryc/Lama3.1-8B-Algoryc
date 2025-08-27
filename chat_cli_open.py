#!/usr/bin/env python3
"""
Interactive CLI Chat with Open-Access Model (TinyLlama)
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import sys

def chat_with_open_model():
    """Chat using open-access TinyLlama model"""
    print("Loading TinyLlama model...")
    try:
        model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        
        print("Chat started! Type 'quit' to exit.")
        print("-" * 50)
        
        while True:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not user_input:
                continue
            
            try:
                # Simple generation without chat template for faster responses
                inputs = tokenizer.encode(user_input, return_tensors="pt")
                outputs = model.generate(
                    inputs, 
                    max_new_tokens=50, 
                    do_sample=True, 
                    temperature=0.7,
                    pad_token_id=tokenizer.eos_token_id
                )
                response = tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True)
                print(f"Assistant: {response}")
            except Exception as e:
                print(f"Error generating response: {e}")
                
    except Exception as e:
        print(f"Failed to load model: {e}")
        return False
    
    return True

def main():
    print("=" * 60)
    print("Interactive Chat with TinyLlama (Open-Access Model)")
    print("=" * 60)
    print("This is a smaller model for testing the chat interface.")
    print("For the full Llama-3.1-8B-Instruct experience, request access first.")
    print("-" * 60)
    
    success = chat_with_open_model()
    
    if success:
        print("\n" + "=" * 60)
        print("Chat completed successfully!")
        print("=" * 60)
        print("To use the full Llama-3.1-8B-Instruct model:")
        print("1. Visit: https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct")
        print("2. Click 'Request access' button")
        print("3. Fill out the access request form")
        print("4. Wait for approval (usually takes 1-2 days)")
        print("5. Run chat_cli.py for the full model experience")

if __name__ == "__main__":
    main()

