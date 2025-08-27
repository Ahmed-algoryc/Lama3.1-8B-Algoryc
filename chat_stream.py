#!/usr/bin/env python3
"""
Streaming Chat with Llama-3.1-8B-Instruct (real-time token output)
"""

import sys
import threading
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer


def chat_streaming():
	print("=" * 60)
	print("Streaming Chat with Llama-3.1-8B-Instruct")
	print("=" * 60)
	print("Type 'quit' to exit.")
	print("-" * 60)

	# Load tokenizer and model with GPU + efficient dtype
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

	conversation: list[dict[str, str]] = []

	while True:
		user_input = input("\nYou: ").strip()
		if user_input.lower() in ["quit", "exit", "q"]:
			print("Goodbye!")
			break
		if not user_input:
			continue

		conversation.append({"role": "user", "content": user_input})

		# Prepare inputs via chat template
		inputs = tokenizer.apply_chat_template(
			conversation,
			add_generation_prompt=True,
			tokenize=True,
			return_dict=True,
			return_tensors="pt",
		)
		inputs = {k: v.to(model.device) for k, v in inputs.items()}

		# Create streamer for real-time tokens
		streamer = TextIteratorStreamer(
			tokenizer,
			skip_prompt=True,
			skip_special_tokens=True,
		)

		gen_kwargs = dict(
			max_new_tokens=300,
			temperature=0.8,
			do_sample=True,
			top_p=0.9,
			top_k=50,
			repetition_penalty=1.1,
			pad_token_id=tokenizer.pad_token_id,
			eos_token_id=tokenizer.eos_token_id,
			streamer=streamer,
		)

		# Run generation in a background thread so we can print tokens as they arrive
		def _generate():
			with torch.inference_mode():
				model.generate(**inputs, **gen_kwargs)

		thread = threading.Thread(target=_generate)
		thread.start()

		print("Assistant: ", end="", flush=True)
		buffer = []
		for token_text in streamer:
			# print tokens as they stream
			print(token_text, end="", flush=True)
			buffer.append(token_text)
		print()

		assistant_text = "".join(buffer).strip()
		conversation.append({"role": "assistant", "content": assistant_text})


if __name__ == "__main__":
	chat_streaming()

