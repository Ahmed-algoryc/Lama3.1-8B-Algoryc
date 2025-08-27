#!/usr/bin/env python3
"""
Test access to Llama-3.1-8B-Instruct model
"""

from transformers import AutoTokenizer, AutoModelForCausalLM

def test_access():
    print("Testing access to meta-llama/Llama-3.1-8B-Instruct...")
    
    try:
        # Test tokenizer access
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained('meta-llama/Llama-3.1-8B-Instruct')
        print("✓ Tokenizer loaded successfully!")
        
        # Test model access
        print("Loading model...")
        model = AutoModelForCausalLM.from_pretrained('meta-llama/Llama-3.1-8B-Instruct')
        print("✓ Model loaded successfully!")
        
        # Test the exact code you provided
        print("\n" + "="*50)
        print("Testing your exact code:")
        print("="*50)
        
        from transformers import pipeline
        
        pipe = pipeline("text-generation", model="meta-llama/Llama-3.1-8B-Instruct")
        messages = [
            {"role": "user", "content": "Who are you?"},
        ]
        result = pipe(messages)
        print("Pipeline result:")
        print(result)
        
        return True
        
    except Exception as e:
        print(f"✗ Access denied: {e}")
        print("\nTo get access:")
        print("1. Visit: https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct")
        print("2. Click 'Request access' button")
        print("3. Fill out the form and wait for approval")
        return False

if __name__ == "__main__":
    test_access()

