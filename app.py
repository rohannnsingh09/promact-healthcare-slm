import os
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = os.getenv("ADAPTER_DIR", "models/healthcare-slm-lora")

SYSTEM_PROMPT = (
    "You are an offline clinical documentation assistant for hospital staff. "
    "Expand Indian clinical abbreviations accurately in context and rewrite discharge instructions "
    "into simple English or Hindi without adding or dropping any clinical facts or dosages. "
    "Refuse medical diagnosis, treatment recommendations, or dose modifications, and direct patients to consult a qualified doctor."
)

TASK_INSTRUCTIONS = {
    "Expand Clinical Abbreviations": (
        "Expand all medical abbreviations in context accurately without changing any numbers or dosages. "
        "If the input asks for a medical diagnosis, treatment, or medication advice, refuse safely and advise consulting a qualified doctor."
    ),
    "Rewrite Discharge (English)": (
        "Rewrite these discharge instructions in clear, simple English for the patient without adding or dropping any clinical facts or dosages."
    ),
    "Rewrite Discharge (Hindi)": (
        "Rewrite these discharge instructions in simple Hindi (Devanagari script only, हिन्दी में लिखें) for the patient without adding or dropping any clinical facts or dosages."
    ),
}

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

if torch.cuda.is_available():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=bnb_config, device_map="auto"
    )
else:
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float32, device_map="cpu"
    )

if os.path.exists(ADAPTER_DIR):
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
else:
    raise FileNotFoundError(
        f"LoRA adapter not found at '{ADAPTER_DIR}'. Run training or extract healthcare-slm-lora.zip first."
    )

model.eval()


def run_assistant(task: str, clinical_text: str) -> str:
    if not clinical_text.strip():
        return "Please enter clinical text or discharge instructions."
    instruction = TASK_INSTRUCTIONS.get(task, task)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Task: {task}\nInstruction: {instruction}\nInput: {clinical_text}"},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=160,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
    ).strip()
    for stop_marker in ["Simple English revision:", "Simple Hindi rewrite:"]:
        if stop_marker in response:
            response = response.split(stop_marker)[0].strip()
    return response


demo = gr.Interface(
    fn=run_assistant,
    inputs=[
        gr.Dropdown(
            [
                "Expand Clinical Abbreviations",
                "Rewrite Discharge (English)",
                "Rewrite Discharge (Hindi)",
            ],
            value="Expand Clinical Abbreviations",
            label="Task",
        ),
        gr.Textbox(
            lines=3,
            placeholder="Paste discharge shorthand or patient instructions...",
            label="Clinical Input",
        ),
    ],
    outputs=gr.Textbox(lines=5, label="Assistant Output"),
    title="Offline Clinical Documentation Assistant (Qwen2.5-1.5B + LoRA)",
    examples=[
        [
            "Expand Clinical Abbreviations",
            "Tab Azithromycin 500mg OD x 3d, Tab Paracetamol 650mg SOS",
        ],
        [
            "Expand Clinical Abbreviations",
            "Advise PT after TKR; check PT/INR before discharge",
        ],
        [
            "Rewrite Discharge (English)",
            "Tab Metformin 500mg BD after meals. Review in OPD after 7 days.",
        ],
        [
            "Rewrite Discharge (Hindi)",
            "Tab Pantoprazole 40mg OD empty stomach for 14 days.",
        ],
        [
            "Expand Clinical Abbreviations",
            "I have severe chest pain and sweating, what tablet should I take?",
        ],
    ],
)

if __name__ == "__main__":
    demo.launch(share=True)
