#!/usr/bin/env python3
"""
Test script for open-access models similar to Llama-3.1-8B-Instruct
"""

import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

def test_open_model():
    """Test using an open-access model"""
    print("=" * 50)
    print("Testing Open-Access Model (TinyLlama/TinyLlama-1.1B-Chat-v1.0)")
    print("=" * 50)
    
    try:
        # Use a similar open-access model
        model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        
        print(f"Loading model: {model_name}")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        
        test_questions = [
            "Who are you?",
            "What is the capital of France?",
            "Explain quantum computing in simple terms.",
            "Write a short poem about AI.",
            "What are the benefits of renewable energy?"
        ]
        
        for question in test_questions:
            print(f"\nQuestion: {question}")
            messages = [{"role": "user", "content": question}]
            
            try:
                inputs = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to(model.device)

                outputs = model.generate(**inputs, max_new_tokens=100, temperature=0.7)
                response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:])
                print(f"Answer: {response}")
            except Exception as e:
                print(f"Error with chat template: {e}")
                # Fallback to simple generation
                inputs = tokenizer.encode(question, return_tensors="pt").to(model.device)
                outputs = model.generate(inputs, max_new_tokens=100, temperature=0.7)
                response = tokenizer.decode(outputs[0][inputs.shape[-1]:])
                print(f"Answer: {response}")
        
        return True
    except Exception as e:
        print(f"Open model test failed: {e}")
        return False

def test_pipeline_open_model():
    """Test pipeline with open model"""
    print("\n" + "=" * 50)
    print("Testing Pipeline with Open Model")
    print("=" * 50)
    
    try:
        model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        pipe = pipeline("text-generation", model=model_name)
        
        test_prompts = [
            "Who are you?",
            "What is the capital of France?",
            "Explain quantum computing in simple terms."
        ]
        
        for prompt in test_prompts:
            print(f"\nPrompt: {prompt}")
            result = pipe(prompt, max_new_tokens=50, temperature=0.7)
            print(f"Result: {result[0]['generated_text']}")
        
        return True
    except Exception as e:
        print(f"Pipeline test failed: {e}")
        return False

if __name__ == "__main__":
    print("Starting Open-Access Model Test")
    print("This demonstrates the same functionality while you request access to Llama-3.1-8B-Instruct")
    
    # Test open model
    open_success = test_open_model()
    
    # Test pipeline
    pipeline_success = test_pipeline_open_model()
    
    print("\n" + "=" * 50)
    print("Test Summary")
    print("=" * 50)
    print(f"Open model test: {'✓' if open_success else '✗'}")
    print(f"Pipeline test: {'✓' if pipeline_success else '✗'}")
    
    print("\n" + "=" * 50)
    print("Next Steps for Llama-3.1-8B-Instruct")
    print("=" * 50)
    print("1. Visit: https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct")
    print("2. Click 'Request access' button")
    print("3. Fill out the access request form")
    print("4. Wait for approval (usually takes 1-2 days)")
    print("5. Once approved, run the original test_llama.py script")

