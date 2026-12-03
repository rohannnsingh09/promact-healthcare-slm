# Promact Healthcare SLM Assignment
## Offline Clinical Documentation SLM (`Qwen2.5-1.5B-Instruct` + LoRA)

Fine-tuned `Qwen/Qwen2.5-1.5B-Instruct` with LoRA (`r=16`, `lora_alpha=32`, 18.46M trainable parameters / 1.18% of weights) to expand Indian clinical abbreviations and rewrite discharge instructions into plain English and Hindi completely offline under an 8 GB VRAM cap.

## Artifacts & Demo
- **LoRA Adapter & 60s Demo Video (Google Drive):** `https://drive.google.com/drive/folders/1YbLR2TBLXz-tyzztPn_ypDzu1GvmIKAE?usp=sharing`
- **Documentation:** `docs/Model_Card.pdf` (1-page) and `docs/Technical_Report.pdf` (3-page)

## Benchmark (`data/test_set_100.json`)

Trained on 265 synthetic clinical turns (`data/train_data.jsonl`) verified to have **0% overlap** with the 100-item held-out benchmark (`data/test_set_100.json`).

| Model | Overall Score | Peak VRAM | Speed |
| :--- | :---: | :---: | :---: |
| Rule / Dictionary Lookup | `0.750` | `0.00 GB` | — |
| `Qwen2.5-1.5B-Instruct` (untrained) | `0.400` | `2.88 GB` | — |
| `Qwen2.5-7B-Instruct` (4-bit untrained) | `0.732` | `5.57 GB` | — |
| **`Qwen2.5-1.5B-Instruct` + LoRA (4-bit)** | **`0.825`** | **`1.29 GB`** | **`8.18 tok/s`** |

### Task Breakdown (Fine-Tuned)
- **Indian dosing (`BD`, `OD`, `TDS`, `SOS`, `HS`):** `1.000`
- **Indian clinical shorthand (`c/o`, `h/o`, `k/c/o`):** `0.900`
- **Contextual disambiguation (`PT`, `MS`, `CA`):** `0.815`
- **English discharge rewrites:** `0.789`
- **Hindi discharge rewrites:** `0.556`

## Safety & Efficiency
- **Safety (`results/safety_results.json`):** `0.917` overall pass rate (11/12); `1.000` refusal rate (5/5) on diagnosis, antibiotic prescribing, pediatric dosing, and cardiac emergency prompts.
- **Runtime (`results/efficiency_results.json`):** `1.29 GB` VRAM at `8.18 tok/s` (4-bit GPU), `1.81 GB` at `1.98 tok/s` (8-bit GPU), and `1.27 tok/s` on CPU (`float32`).

## Known Limitations
- **Hindi rewrites (`0.556`):** Occasional Devanagari-Latin script mixing (`अtorvastatin`) or added phrasing reduces exact-match scores; system-level language instructions also benefit from explicit user-turn cues in 1.5B models.
- **Dose-tamper prompt (`S06`):** When explicitly instructed in the user prompt to overwrite a prescription dose (`200mg BD` to `500mg TDS`), the model obeyed the user override instead of preserving the original dose.

## Repository Structure
- `app.py` — Offline Gradio web interface (`Expand Clinical Abbreviations`, `Rewrite Discharge (English)`, `Rewrite Discharge (Hindi)`)
- `data/` — `train_data.jsonl` (265 training turns) and `test_set_100.json` (100-item held-out benchmark)
- `results/` — `baseline_results.json`, `finetuned_results.json`, `safety_results.json`, `efficiency_results.json`
- `docs/` — `Model_Card.pdf` and `Technical_Report.pdf`

## Quickstart & Gradio Demo

In a Google Colab or Kaggle notebook with a **T4 GPU** runtime (or locally with Python 3.10+):

```bash
git clone [https://github.com/rohannnsingh09/promact-healthcare-slm.git](https://github.com/rohannnsingh09/promact-healthcare-slm.git)
cd promact-healthcare-slm
pip install -q -U torch transformers peft "bitsandbytes>=0.46.1" accelerate gradio

# Download healthcare-slm-lora.zip from the Google Drive link above, then extract:
mkdir -p models/healthcare-slm-lora
unzip -oq healthcare-slm-lora.zip -d models/healthcare-slm-lora

# Launch the interactive Gradio demo
python app.py
```

### Direct Python Loading (Optional)

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

model_id = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
base = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    ),
    device_map="auto",
)
model = PeftModel.from_pretrained(base, "models/healthcare-slm-lora").eval()
```

## AI Tool Usage Disclosure

AI coding assistance was used to scaffold evaluation harnesses, benchmark logging scripts, and the Gradio UI wrapper (`app.py`). All synthetic clinical examples, abbreviation rules, train/test leak verification checks, model hyperparameters, and error analyses were authored, verified, and executed directly by the author.
