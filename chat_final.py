#!/usr/bin/env python3
"""
Final Chat with Llama-3.1-8B-Instruct - Complete Responses with Prompt Engineering
"""

import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import sys
import re

def is_response_complete(text):
    """Check if response appears to be complete"""
    # Remove common incomplete endings
    text = text.strip()
    if not text:
        return False
    
    # Check for proper ending punctuation
    if text.endswith(('.', '!', '?', '."', '!"', '?"', '."', '!"', '?"')):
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

def generate_complete_response_advanced(pipe, user_input, max_attempts=3):
    """Generate a complete response with advanced prompt engineering"""
    try:
        # Enhanced prompt engineering for better responses
        if "story" in user_input.lower() or "tale" in user_input.lower():
            prompt = f"""User: {user_input}

Assistant: I'll tell you a complete story with a proper beginning, middle, and ending.

"""
        elif "explain" in user_input.lower() or "how" in user_input.lower() or "what" in user_input.lower():
            prompt = f"""User: {user_input}

Assistant: I'll provide a complete and thorough explanation.

"""
        else:
            prompt = f"""User: {user_input}

Assistant: I'll give you a complete and meaningful response.

"""
        
        full_response = ""
        attempts = 0
        
        while attempts < max_attempts and not is_response_complete(full_response):
            attempts += 1
            
            if attempts == 1:
                # First attempt with longer generation
                result = pipe(
                    prompt,
                    max_new_tokens=400,
                    temperature=0.8,
                    do_sample=True,
                    top_p=0.9,
                    top_k=50,
                    repetition_penalty=1.1,
                    pad_token_id=pipe.tokenizer.eos_token_id,
                    eos_token_id=pipe.tokenizer.eos_token_id
                )
            else:
                # Subsequent attempts to complete the response
                continuation_prompt = prompt + full_response
                result = pipe(
                    continuation_prompt,
                    max_new_tokens=200,
                    temperature=0.7,
                    do_sample=True,
                    top_p=0.9,
                    repetition_penalty=1.1,
                    pad_token_id=pipe.tokenizer.eos_token_id,
                    eos_token_id=pipe.tokenizer.eos_token_id
                )
            
            # Extract the generated text
            generated_text = result[0]['generated_text']
            
            # Find the assistant's response
            if "Assistant:" in generated_text:
                assistant_response = generated_text.split("Assistant:")[-1].strip()
            else:
                assistant_response = generated_text[len(prompt):].strip()
            
            # Clean up the response
            assistant_response = assistant_response.replace("<|endoftext|>", "").strip()
            
            if attempts == 1:
                full_response = assistant_response
            else:
                # Append new content to existing response
                if len(generated_text) > len(continuation_prompt):
                    new_content = generated_text[len(continuation_prompt):].strip()
                    full_response += " " + new_content
            
            print(f"Attempt {attempts}: Generated {len(full_response)} characters")
            
            # If response is getting too long, stop
            if len(full_response) > 1000:
                break
        
        # Final cleanup
        full_response = full_response.strip()
        
        # Ensure it ends with proper punctuation
        if not full_response.endswith(('.', '!', '?')):
            full_response += "."
        
        return full_response
        
    except Exception as e:
        print(f"Error in generation: {e}")
        return None

def chat_final():
    """Final chat with advanced prompt engineering"""
    print("Loading Llama-3.1-8B-Instruct model...")
    try:
        pipe = pipeline("text-generation", model="meta-llama/Llama-3.1-8B-Instruct")
        
        print("Chat started! Type 'quit' to exit.")
        print("This version uses advanced prompt engineering for complete responses.")
        print("-" * 50)
        
        while True:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not user_input:
                continue
            
            print("Generating complete response...")
            response = generate_complete_response_advanced(pipe, user_input)
            
            if response:
                print(f"Assistant: {response}")
                print(f"\nResponse length: {len(response)} characters")
            else:
                print("Sorry, I couldn't generate a response. Please try again.")
                
    except Exception as e:
        print(f"Failed to load model: {e}")
        return False
    
    return True

def chat_with_direct_model_advanced():
    """Direct model approach with advanced prompt engineering"""
    print("Loading model directly...")
    try:
        tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", use_fast=True)
        # Ensure pad token is set for generation
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
 
        # Prefer GPU with automatic device mapping and efficient dtype
        preferred_dtype = torch.bfloat16 if torch.cuda.is_available() else None
        model = AutoModelForCausalLM.from_pretrained(
            "meta-llama/Llama-3.1-8B-Instruct",
            device_map="auto",
            torch_dtype=preferred_dtype,
        )
        model.eval()
 
        print("Chat started! Type 'quit' to exit.")
        print("This version uses advanced prompt engineering for complete responses.")
        print("-" * 50)
        
        while True:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not user_input:
                continue
            
            try:
                print("Generating complete response...")
                
                # Enhanced prompt engineering
                if "story" in user_input.lower():
                    enhanced_input = f"{user_input} Please provide a complete story with a proper ending."
                elif "explain" in user_input.lower():
                    enhanced_input = f"{user_input} Please provide a complete and thorough explanation."
                else:
                    enhanced_input = f"{user_input} Please provide a complete and meaningful response."
                
                messages = [{"role": "user", "content": enhanced_input}]
                
                inputs = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
 
                # Move inputs to the same device(s) as the model
                inputs = {k: v.to(model.device) for k, v in inputs.items()}
 
                gen_kwargs = dict(
                    max_new_tokens=400,
                    temperature=0.8,
                    do_sample=True,
                    top_p=0.9,
                    top_k=50,
                    repetition_penalty=1.1,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
 
                with torch.inference_mode():
                    outputs = model.generate(**inputs, **gen_kwargs)
                 
                response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
                 
                # Clean up response
                response = response.strip()
                if response.startswith("Assistant:"):
                    response = response[10:].strip()
                 
                # Ensure complete response
                if not is_response_complete(response):
                    print("Response seems incomplete, generating more...")
                    extra_inputs = tokenizer.encode(response, return_tensors="pt").to(model.device)
                    with torch.inference_mode():
                        extra_outputs = model.generate(
                            extra_inputs,
                            max_new_tokens=200,
                            temperature=0.7,
                            do_sample=True,
                            top_p=0.9,
                            repetition_penalty=1.1,
                            pad_token_id=tokenizer.pad_token_id,
                            eos_token_id=tokenizer.eos_token_id,
                        )
                    extra_response = tokenizer.decode(extra_outputs[0][extra_inputs.shape[-1]:], skip_special_tokens=True)
                    response += " " + extra_response
                 
                print(f"Assistant: {response}")
                print(f"\nResponse length: {len(response)} characters")
                 
            except Exception as e:
                print(f"Error generating response: {e}")
                 
    except Exception as e:
        print(f"Failed to load model: {e}")
        return False
     
    return True

def main():
    print("=" * 60)
    print("Final Chat with Llama-3.1-8B-Instruct")
    print("=" * 60)
    print("Advanced prompt engineering for complete responses.")
    
    print("\nChoose your approach:")
    print("1. Pipeline with advanced prompt engineering")
    print("2. Direct model with enhanced prompts")
    print("3. Exit")
    
    while True:
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == "1":
            success = chat_final()
            break
        elif choice == "2":
            success = chat_with_direct_model_advanced()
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
