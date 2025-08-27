#!/usr/bin/env python3
"""
Optimized Interactive Chat with Llama-3.1-8B-Instruct
"""

import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import sys

def chat_optimized():
    """Optimized chat with better response handling"""
    print("Loading Llama-3.1-8B-Instruct model...")
    try:
        # Use pipeline for better performance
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
            
            try:
                # Use simple text generation instead of chat template for better control
                prompt = f"User: {user_input}\nAssistant:"
                
                result = pipe(
                    prompt, 
                    max_new_tokens=200,  # Increased for complete responses
                    temperature=0.7,
                    do_sample=True,
                    top_p=0.9,
                    repetition_penalty=1.1,
                    pad_token_id=pipe.tokenizer.eos_token_id,
                    eos_token_id=pipe.tokenizer.eos_token_id
                )
                
                # Extract the assistant's response
                full_response = result[0]['generated_text']
                
                # Find the assistant's part
                if "Assistant:" in full_response:
                    assistant_response = full_response.split("Assistant:")[-1].strip()
                else:
                    # If no "Assistant:" found, take everything after the prompt
                    assistant_response = full_response[len(prompt):].strip()
                
                # Clean up the response
                assistant_response = assistant_response.replace("<|endoftext|>", "").strip()
                
                print(f"Assistant: {assistant_response}")
                
            except Exception as e:
                print(f"Error generating response: {e}")
                print("Trying alternative method...")
                
                try:
                    # Fallback to direct model with simpler approach
                    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
                    model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
                    
                    # Simple prompt format
                    prompt = f"User: {user_input}\nAssistant:"
                    inputs = tokenizer.encode(prompt, return_tensors="pt")
                    
                    outputs = model.generate(
                        inputs,
                        max_new_tokens=200,
                        temperature=0.7,
                        do_sample=True,
                        top_p=0.9,
                        repetition_penalty=1.1,
                        pad_token_id=tokenizer.eos_token_id,
                        eos_token_id=tokenizer.eos_token_id
                    )
                    
                    response = tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True)
                    print(f"Assistant: {response}")
                    
                except Exception as e2:
                    print(f"Fallback also failed: {e2}")
                
    except Exception as e:
        print(f"Failed to load model: {e}")
        return False
    
    return True

def chat_with_chat_template():
    """Chat using chat template for more structured conversations"""
    print("Loading model with chat template...")
    try:
        tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
        model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
        
        print("Chat started! Type 'quit' to exit.")
        print("-" * 50)
        
        # Keep conversation history
        conversation = []
        
        while True:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not user_input:
                continue
            
            # Add user message to conversation
            conversation.append({"role": "user", "content": user_input})
            
            try:
                inputs = tokenizer.apply_chat_template(
                    conversation,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to(model.device)

                outputs = model.generate(
                    **inputs, 
                    max_new_tokens=200,  # Increased for complete responses
                    temperature=0.7,
                    do_sample=True,
                    top_p=0.9,
                    repetition_penalty=1.1,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id
                )
                
                response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
                print(f"Assistant: {response}")
                
                # Add assistant response to conversation history
                conversation.append({"role": "assistant", "content": response})
                
            except Exception as e:
                print(f"Error generating response: {e}")
                
    except Exception as e:
        print(f"Failed to load model: {e}")
        return False
    
    return True

def main():
    print("=" * 60)
    print("Optimized Chat with Llama-3.1-8B-Instruct")
    print("=" * 60)
    
    print("\nChoose your approach:")
    print("1. Optimized pipeline (faster, complete responses)")
    print("2. Chat template (structured conversation)")
    print("3. Exit")
    
    while True:
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == "1":
            success = chat_optimized()
            break
        elif choice == "2":
            success = chat_with_chat_template()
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

