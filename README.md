# Financial sentiment classification: TF-IDF vs DistilBERT

A comparative NLP study investigating whether pretrained contextual representations improve financial sentiment classification and where both approaches fail.

## Methodology

Financial PhraseBank (75% agreement): 3,448 unique sentences in the original run, split into 2,413 training, 517 validation and 518 test observations. The baseline uses TF-IDF and class-weighted logistic regression, with 12 configurations selected on validation macro-F1. DistilBERT is fully fine-tuned with weighted cross-entropy, AdamW and validation-based checkpoint selection. Both models use the same test set.

## Results (original run; pending rerun)

| Model | Macro-F1 | Accuracy | Errors |
|---|---:|---:|---:|
| TF-IDF + logistic regression | 0.810 | 85.5% | 75 |
| DistilBERT | 0.886 | 91.1% | 46 |

Relative error reduction: 38.7%. DistilBERT corrected 54 baseline errors but missed 26 observations the baseline classified correctly. Exploratory probes indicate remaining difficulties with financial loss expressions and numerical comparisons.

Supplementary baseline nested CV: 0.809 ± 0.016 (mean and fold SD). This uses the full corpus and is not an independent confirmation of holdout performance.

## Reproduce

From the repository root, create an environment and launch Jupyter:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Run `notebooks/01_tfidf_baseline.ipynb` and then `notebooks/02_distilbert.ipynb` from fresh kernels. Internet access is required for the initial dataset and model downloads. CUDA, Apple MPS or CPU is selected automatically. Generated data and model artifacts are excluded from Git. Dependency versions are not yet pinned; record the working environment after verification.

## Limitations

Single transformer seed, one dataset, no external validation, exploratory rather than systematic linguistic probes, and different robustness evaluation protocols. The comparison does not isolate the effect of attention. The selected baseline C is at the upper search boundary. Results above come from the original notebooks and have not yet been reproduced with this cleaned version.

## References

- Malo et al. (2014). Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts.
- Sanh et al. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. https://arxiv.org/abs/1910.01108
- Dataset: https://huggingface.co/datasets/takala/financial_phrasebank
- Model: https://huggingface.co/distilbert/distilbert-base-uncased
