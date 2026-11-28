import gradio as gr
import torch
import re
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
model.eval()
user_memory = {}

def chatbot(message, history):
    try:
        if not isinstance(message, str) or not message.strip():
            return "Please enter a question."
        message = message.strip()

        name_match = re.search(r"\bmy name is\s+([A-Za-z]+(?:\s+[A-Za-z]+)*)", message, re.IGNORECASE)
        if name_match:
            user_memory["name"] = name_match.group(1).strip()
            return f"Nice to meet you, {user_memory['name']}!"

        if re.search(r"\b(what is my name|what's my name|do you remember my name)\b", message, re.IGNORECASE):
            return f"Your name is {user_memory['name']}." if "name" in user_memory else "You haven't told me your name yet."

        messages = [{"role": "system", "content": "You are a helpful AI assistant. Give clear and accurate answers."}]
        for item in history:
            if not isinstance(item, dict):
                continue
            role, value = item.get("role"), item.get("content", "")
            if role in ["user", "assistant"]:
                if isinstance(value, list):
                    value = " ".join(str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in value)
                messages.append({"role": role, "content": str(value)})
        messages.append({"role": "user", "content": message})

        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt")
        with torch.inference_mode():
            outputs = model.generate(**inputs, max_new_tokens=180, do_sample=False,
                                     repetition_penalty=1.1, no_repeat_ngram_size=3,
                                     pad_token_id=tokenizer.eos_token_id)
        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True).strip()
        if not response:
            response = "Please try asking another question."
        input_tokens = inputs["input_ids"].shape[1]
        output_tokens = tokenizer(response, return_tensors="pt")["input_ids"].shape[1]
        return f"{response}\n\n---\nToken usage: {input_tokens} input | {output_tokens} output"
    except Exception as e:
        return f"Something went wrong: {str(e)}"

demo = gr.ChatInterface(fn=chatbot, title="AI Chat Assistant",
                        description="A conversational AI assistant powered by Qwen2.5.",
                        examples=["What is Python?", "Explain Artificial Intelligence.",
                                  "What is Machine Learning?"])
if __name__ == "__main__":
    demo.launch()
