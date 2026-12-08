# Qwen-LLM-Support-Chatbot

E-commerce customer service chatbot based on Qwen2.5-1.5B-Instruct (LoRA, QLoRA, vLLM).

Status: project initialization.

## Context and goal

## Dataset
Bitext Customer Support LLM Chatbot Training Dataset (hybrid synthetic, English).

## Project structure
- `notebooks/`: exploration and explanations
- `src/`: data, training, evaluation, benchmark code
- `configs/`: LoRA, QLoRA and generation settings
- `app/`: Streamlit interface
- `requirements/`: one file per environment
- `reports/`: metrics and figures

## Setup

Local environment (Windows, Python 3.12, no GPU):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Training

## Evaluation

## Deployment (vLLM, Streamlit, Docker)

## Limitations
