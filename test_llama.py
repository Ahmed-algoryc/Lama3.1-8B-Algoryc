#!/usr/bin/env python3
"""
Test script for Llama-3.1-8B-Instruct model
"""

import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

def test_pipeline_approach():
    """Test using the pipeline approach"""
    print("=" * 50)
    print("Testing Pipeline Approach")
    print("=" * 50)
    
    try:
        # Use a pipeline as a high-level helper
        pipe = pipeline("text-generation", model="meta-llama/Llama-3.1-8B-Instruct")
        messages = [
            {"role": "user", "content": "Who are you?"},
        ]
        result = pipe(messages)
        print("Pipeline Result:")
        print(result)
        return True
    except Exception as e:
        print(f"Pipeline approach failed: {e}")
        return False

def test_direct_loading():
    """Test using direct model loading approach"""
    print("\n" + "=" * 50)
    print("Testing Direct Loading Approach")
    print("=" * 50)
    
    try:
        # Load model directly
        tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
        model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
        
        messages = [
            {"role": "user", "content": "Who are you?"},
        ]
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)

        outputs = model.generate(**inputs, max_new_tokens=40)
        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:])
        print("Direct Loading Result:")
        print(response)
        return True
    except Exception as e:
        print(f"Direct loading approach failed: {e}")
        return False

def test_additional_questions():
    """Test with additional questions"""
    print("\n" + "=" * 50)
    print("Testing Additional Questions")
    print("=" * 50)
    
    try:
        tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
        model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
        
        test_questions = [
            "What is the capital of France?",
            "Explain quantum computing in simple terms.",
            "Write a short poem about AI.",
            "What are the benefits of renewable energy?"
        ]
        
        for question in test_questions:
            print(f"\nQuestion: {question}")
            messages = [{"role": "user", "content": question}]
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
        
        return True
    except Exception as e:
        print(f"Additional questions test failed: {e}")
        return False

if __name__ == "__main__":
    print("Starting Llama-3.1-8B-Instruct Model Test")
    print("This may take some time to download the model on first run...")
    
    # Test pipeline approach
    pipeline_success = test_pipeline_approach()
    
    # Test direct loading approach
    direct_success = test_direct_loading()
    
    # Test additional questions if direct loading worked
    if direct_success:
        additional_success = test_additional_questions()
    
    print("\n" + "=" * 50)
    print("Test Summary")
    print("=" * 50)
    print(f"Pipeline approach: {'✓' if pipeline_success else '✗'}")
    print(f"Direct loading approach: {'✓' if direct_success else '✗'}")
    if direct_success:
        print(f"Additional questions: {'✓' if additional_success else '✗'}")

