# MDLM Fine-Tuning Checkpoint

Model: `Qwen/Qwen2-1.5B-Instruct`
Dataset: `allenai/c4`
Epochs: 3
Steps: 99999
Final loss: 3.1240

## Sampling

```bash
python scripts/mdlm_sampler.py \
    --checkpoint artifacts/generated/ablation-gated-bidir-1.5b/checkpoint \
    --prompt "Your prompt here"
```
