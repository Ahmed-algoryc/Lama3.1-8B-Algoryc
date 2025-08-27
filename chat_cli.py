#!/usr/bin/env python3
"""
Interactive CLI Chat with Llama-3.1-8B-Instruct
"""

import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import sys

def chat_with_pipeline():
    """Chat using pipeline approach"""
    print("Loading model with pipeline...")
    try:
        pipe = pipeline("text-generation", model="meta-llama/Llama-3.1-8B-Instruct")
        
        print("Chat started! Type 'quit' to exit.")
        print("-" * 50)
        
        while True:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not user_input:
                continue
            
            messages = [{"role": "user", "content": user_input}]
            
            try:
                result = pipe(messages, max_new_tokens=532, temperature=0.7)
                response = result[0]['generated_text']
                # Extract just the assistant's response
                if "assistant" in response.lower():
                    response = response.split("assistant")[-1].strip()
                print(f"Assistant: {response}")
            except Exception as e:
                print(f"Error generating response: {e}")
                
    except Exception as e:
        print(f"Failed to load model: {e}")
        return False
    
    return True

def chat_with_direct_model():
    """Chat using direct model loading"""
    print("Loading model directly...")
    try:
        tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
        model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
        
        print("Chat started! Type 'quit' to exit.")
        print("-" * 50)
        
        while True:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not user_input:
                continue
            
            messages = [{"role": "user", "content": user_input}]
            
            try:
                inputs = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to(model.device)

                outputs = model.generate(**inputs, max_new_tokens=100, temperature=0.7)
                response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
                print(f"Assistant: {response}")
            except Exception as e:
                print(f"Error generating response: {e}")
                
    except Exception as e:
        print(f"Failed to load model: {e}")
        return False
    
    return True

def main():
    print("=" * 60)
    print("Interactive Chat with Llama-3.1-8B-Instruct")
    print("=" * 60)
    
    print("\nChoose your approach:")
    print("1. Pipeline approach (simpler)")
    print("2. Direct model loading (more control)")
    print("3. Exit")
    
    while True:
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == "1":
            success = chat_with_pipeline()
            break
        elif choice == "2":
            success = chat_with_direct_model()
            break
        elif choice == "3":
            print("Goodbye!")
            return
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")
    
    if not success:
        print("\n" + "=" * 60)
        print("ACCESS REQUIRED")
        print("=" * 60)
        print("To use Llama-3.1-8B-Instruct, you need to:")
        print("1. Visit: https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct")
        print("2. Click 'Request access' button")
        print("3. Fill out the access request form")
        print("4. Wait for approval (usually takes 1-2 days)")
        print("5. Run this script again once approved")

if __name__ == "__main__":
    main()
