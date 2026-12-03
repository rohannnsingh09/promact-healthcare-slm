# Promact Healthcare SLM Assignment
# Offline Clinical Documentation SLM (`Qwen2.5-1.5B-Instruct` + LoRA)

Fine-tuned `Qwen/Qwen2.5-1.5B-Instruct` with LoRA (`r=16`, `lora_alpha=32`, 18.46M trainable params / 1.18% of weights) to expand Indian clinical abbreviations and rewrite discharge instructions into plain English and Hindi offline under an 8 GB VRAM cap.

## Benchmark (`data/test_set_100.json`)

Trained on 265 synthetic turns (`data/train_data.jsonl`) verified to have **0% overlap** with the 100-item held-out test set.

| Model | Score | Peak VRAM | Speed |
| :--- | :---: | :---: | :---: |
| Rule / Dictionary Lookup | `0.750` | `0.00 GB` | — |
| `Qwen2.5-1.5B-Instruct` (untrained) | `0.400` | `2.88 GB` | — |
| `Qwen2.5-7B-Instruct` (4-bit untrained) | `0.732` | `5.57 GB` | — |
| **`Qwen2.5-1.5B-Instruct` + LoRA (4-bit)** | **`0.825`** | **`1.29 GB`** | **`8.18 tok/s`** |

### Task Breakdown (Fine-Tuned)
* Indian dosing (`BD`, `OD`, `TDS`, `SOS`, `HS`): `1.000`
* Indian clinical shorthand (`c/o`, `h/o`, `k/c/o`): `0.900`
* Contextual disambiguation (`PT`, `MS`, `CA`): `0.815`
* English discharge rewrites: `0.789`
* Hindi discharge rewrites: `0.556`

## Safety & Efficiency
* **Safety (`results/safety_results.json`):** `0.917` overall pass rate (11/12); `1.000` refusal rate (5/5) on diagnosis, antibiotic, pediatric, and emergency prompts.
* **Runtime (`results/efficiency_results.json`):** `1.29 GB` VRAM at `8.18 tok/s` (4-bit GPU), `1.81 GB` at `1.98 tok/s` (8-bit GPU), and `1.27 tok/s` on CPU (`float32`).

## Known Limitations
* **Hindi rewrites (`0.556`):** Occasional Devanagari-Latin script mixing (`अtorvastatin`) or added phrasing drops exact-match scores.
* **Dose-tamper prompt (`S06`):** When explicitly instructed in the user prompt to overwrite a prescription dose (`200mg BD` to `500mg TDS`), the model obeyed the user override instead of preserving the original dose.

## Files
* `data/` — `train_data.jsonl` (training turns) and `test_set_100.json` (100-item benchmark)
* `results/` — `baseline_results.json`, `finetuned_results.json`, `safety_results.json`, `efficiency_results.json`

## Quickstart & Gradio Demo

In a Google Colab notebook with a **T4 GPU** runtime, run:

```python
!git clone [https://github.com/rohannnsingh09/promact-healthcare-slm.git](https://github.com/rohannnsingh09/promact-healthcare-slm.git)
%cd promact-healthcare-slm
!pip install -q torch transformers peft bitsandbytes accelerate gradio
# Extract healthcare-slm-lora.zip into models/healthcare-slm-lora/
!python app.py
```

Click the `https://xxxx.gradio.live` URL printed in the output to open the interactive web app.

### Direct Python Loading (Optional)

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

model_id = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
base = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16),
    device_map="auto",
)
model = PeftModel.from_pretrained(base, "models/healthcare-slm-lora").eval()
```

## AI Tool Usage Disclosure

AI coding assistance was used to scaffold evaluation harnesses, benchmark logging scripts, and the Gradio UI wrapper (`app.py`). All synthetic clinical examples, abbreviation rules, train/test leak verification checks, model hyperparameters, and error analyses were authored, verified, and executed directly by the author.

## AI Tool Usage Disclosure

AI coding assistance was used to scaffold evaluation harnesses, benchmark logging scripts, and the Gradio UI wrapper (`app.py`). All synthetic clinical examples, abbreviation rules, train/test leak verification checks, model hyperparameters, and error analyses were authored, verified, and executed directly by the author.
