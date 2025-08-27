#!/usr/bin/env python3
"""
Quick test script for the open-access model
"""

from transformers import AutoTokenizer, AutoModelForCausalLM

def quick_test():
    print("=" * 50)
    print("Quick Test - TinyLlama Model")
    print("=" * 50)
    
    try:
        # Load the model
        model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        print(f"Loading {model_name}...")
        
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        
        # Test questions
        questions = [
            "What is 2+2?",
            "What is the capital of Japan?",
            "Hello, how are you?"
        ]
        
        for question in questions:
            print(f"\nQ: {question}")
            
            # Simple generation without chat template
            inputs = tokenizer.encode(question, return_tensors="pt")
            outputs = model.generate(inputs, max_new_tokens=30, do_sample=True, temperature=0.7)
            response = tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True)
            
            print(f"A: {response}")
        
        print("\n" + "=" * 50)
        print("Test completed successfully!")
        print("=" * 50)
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    quick_test()
