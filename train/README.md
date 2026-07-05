# train/

Training scripts for the two experimental tracks. All scripts are CLI tools
(`--help` for the full option list) and write checkpoints + metrics under
`outputs/` (gitignored).

| Script | Track | Method |
|---|---|---|
| `transformer_full_ft.py` | Encoder-only Transformer | Full fine-tuning |
| `transformer_lora.py` | Encoder-only Transformer | LoRA (frozen backbone) |
| `llm_qlora.py` | Decoder-only LLM | QLoRA (4-bit NF4 + LoRA + custom classification head) |

See the [root README](../README.md#script-reference) for a description of
what each script does internally, and [Running it](../README.md#running-it)
for full example commands and expected output.
