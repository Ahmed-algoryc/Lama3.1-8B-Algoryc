#!/usr/bin/env python3
"""
Complete Chat with Llama-3.1-8B-Instruct - Full Responses
"""

import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import sys
import re

def generate_complete_response(pipe, user_input, max_tokens=300):
    """Generate a complete response with proper ending detection"""
    try:
        # Create a clear prompt
        prompt = f"User: {user_input}\nAssistant:"
        
        # Generate with better parameters for complete responses
        result = pipe(
            prompt,
            max_new_tokens=max_tokens,
            temperature=0.8,
            do_sample=True,
            top_p=0.9,
            top_k=50,
            repetition_penalty=1.1,
            pad_token_id=pipe.tokenizer.eos_token_id,
            eos_token_id=pipe.tokenizer.eos_token_id,
            early_stopping=True
        )
        
        # Extract the assistant's response
        full_response = result[0]['generated_text']
        
        # Find the assistant's part
        if "Assistant:" in full_response:
            assistant_response = full_response.split("Assistant:")[-1].strip()
        else:
            assistant_response = full_response[len(prompt):].strip()
        
        # Clean up the response
        assistant_response = assistant_response.replace("<|endoftext|>", "").strip()
        
        # Check if response seems complete (ends with proper punctuation)
        if not assistant_response.endswith(('.', '!', '?', '."', '!"', '?"', '."', '!"', '?"')):
            # If not complete, try to generate more
            print("Generating additional content...")
            additional_result = pipe(
                assistant_response,
                max_new_tokens=100,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=pipe.tokenizer.eos_token_id,
                eos_token_id=pipe.tokenizer.eos_token_id
            )
            additional_text = additional_result[0]['generated_text']
            if len(additional_text) > len(assistant_response):
                assistant_response = additional_text
        
        return assistant_response
        
    except Exception as e:
        print(f"Error in generation: {e}")
        return None

def chat_complete():
    """Chat with complete response generation"""
    print("Loading Llama-3.1-8B-Instruct model...")
    try:
        pipe = pipeline("text-generation", model="meta-llama/Llama-3.1-8B-Instruct")
        
        print("Chat started! Type 'quit' to exit.")
        print("Responses will be complete and meaningful.")
        print("-" * 50)
        
        while True:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not user_input:
                continue
            
            print("Generating response...")
            response = generate_complete_response(pipe, user_input)
            
            if response:
                print(f"Assistant: {response}")
            else:
                print("Sorry, I couldn't generate a response. Please try again.")
                
    except Exception as e:
        print(f"Failed to load model: {e}")
        return False
    
    return True

def chat_with_direct_model():
    """Direct model approach with complete responses"""
    print("Loading model directly...")
    try:
        tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
        model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
        
        print("Chat started! Type 'quit' to exit.")
        print("Responses will be complete and meaningful.")
        print("-" * 50)
        
        while True:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not user_input:
                continue
            
            try:
                print("Generating response...")
                
                # Use chat template for better conversation flow
                messages = [{"role": "user", "content": user_input}]
                
                inputs = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to(model.device)

                # Generate with parameters for complete responses
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=300,  # Increased for complete responses
                    temperature=0.8,
                    do_sample=True,
                    top_p=0.9,
                    top_k=50,
                    repetition_penalty=1.1,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    early_stopping=True
                )
                
                response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
                
                # Clean up response
                response = response.strip()
                if response.startswith("Assistant:"):
                    response = response[10:].strip()
                
                print(f"Assistant: {response}")
                
            except Exception as e:
                print(f"Error generating response: {e}")
                
    except Exception as e:
        print(f"Failed to load model: {e}")
        return False
    
    return True

def main():
    print("=" * 60)
    print("Complete Chat with Llama-3.1-8B-Instruct")
    print("=" * 60)
    print("This version ensures complete, meaningful responses.")
    
    print("\nChoose your approach:")
    print("1. Pipeline with complete response generation")
    print("2. Direct model with chat template")
    print("3. Exit")
    
    while True:
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == "1":
            success = chat_complete()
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
        print("Chat failed. Please try again.")

if __name__ == "__main__":
    main()

