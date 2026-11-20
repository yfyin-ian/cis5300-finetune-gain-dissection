# Scoring

Every item in our evaluation sets (MedMCQA, MedQA, non-medical MMLU) is a four-option multiple-choice question with one correct answer. A system outputs one option per item, so the basic metric is accuracy. Because our question is how much of the fine-tuning gain a grafted model keeps, the script also reports the difference between two systems and the gain recovery of Panigrahi et al. (2023), all with bootstrap confidence intervals.

## Metrics

**Accuracy.** For $n$ items with gold answers $y_i \in \{0,1,2,3\}$ and predictions $\hat y_i$ (a missing prediction counts as wrong):

$$\text{acc} = \frac{1}{n}\sum_{i=1}^{n} \mathbb{1}[\hat y_i = y_i]$$

Accuracy is the standard metric for all three datasets: MedMCQA (Pal et al., 2022), MedQA (Jin et al., 2021) and MMLU (Hendrycks et al., 2021) report it.

**Difference from a base system.** $\Delta = \text{acc} - \text{acc}_{\text{base}}$, computed on the same items.

**Gain recovery.** Given a base model, a fine-tuned model and a third system (a grafted model) evaluated on the same items:

$$\text{recovery} = \frac{\text{acc} - \text{acc}_{\text{base}}}{\text{acc}_{\text{ft}} - \text{acc}_{\text{base}}}$$

A recovery of 1 means the system keeps the whole gain of fine-tuning; 0 means it is no better than the base model. Panigrahi et al. (2023) measure grafted models this way. Recovery is undefined when the fine-tuned and base accuracies are equal, and noisy when the gain is small, so we always read it together with the gain itself.

**Confidence intervals.** We report 95% percentile-bootstrap intervals (Efron and Tibshirani, 1993) with 10,000 resamples and seed 5300. When two or three systems are compared, each resample draws item indices once and applies them to every system (paired bootstrap; Koehn, 2004; Berg-Kirkpatrick et al., 2012). This accounts for all systems answering the same questions, and gives much tighter intervals for differences than comparing two separate intervals. Jeong et al. (2024) use bootstrap intervals in the same way to compare medical and general models.

## Input format

- Gold: a split file from `data/splits/`, one JSON object per line with `id` and `answer` (0-3).
- Predictions: one JSON object per line with `id` and `pred` (0-3, or `null` for no answer). Other fields are ignored. Every gold id must have exactly one prediction; otherwise the script stops with an error.

```json
{"id": "medqa-train-5", "pred": 2}
```

## Usage

The script is `score.py` in this folder, a copy of `code/score.py` in the repository. It needs only NumPy. Run from the repository root:

Accuracy of one system:

```bash
python code/score.py --gold data/splits/medmcqa_test.jsonl \
    --pred runs/2026-11-18-simple-baseline/medmcqa_test.majority.jsonl
```

```
n          16852
accuracy   29.25%  95% CI [28.55, 29.94]
```

Difference from a base system (here: the base Qwen3-1.7B against the majority-class baseline on MedQA dev):

```bash
python code/score.py --gold data/splits/medqa_dev.jsonl \
    --pred runs/2026-11-18-base-model/medqa_dev.mc.jsonl \
    --base runs/2026-11-18-simple-baseline/medqa_dev.majority.jsonl
```

```
n          1000
accuracy   42.70%  95% CI [39.60, 45.70]
base       22.40%  95% CI [19.90, 25.00]
pred-base  20.30 points  paired 95% CI [15.90, 24.50]
```

Adding `--ft <fine-tuned predictions>` also prints gain recovery with its paired-bootstrap interval. `--json` prints every number as one JSON object.

## References

- Berg-Kirkpatrick, T., Burkett, D., and Klein, D. (2012). An empirical investigation of statistical significance in NLP. EMNLP-CoNLL.
- Efron, B., and Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman & Hall.
- Hendrycks, D., et al. (2021). Measuring massive multitask language understanding. ICLR.
- Jeong, D. P., et al. (2024). Medical adaptation of large language and vision-language models: Are we making progress? EMNLP.
- Jin, D., et al. (2021). What disease does this patient have? A large-scale open domain question answering dataset from medical exams. Applied Sciences.
- Koehn, P. (2004). Statistical significance tests for machine translation evaluation. EMNLP.
- Pal, A., Umapathi, L. K., and Sankarasubbu, M. (2022). MedMCQA: A large-scale multi-subject multi-choice dataset for medical domain question answering. CHIL.
- Panigrahi, A., Saunshi, N., Zhao, H., and Arora, S. (2023). Task-specific skill localization in fine-tuned language models. ICML.
- Wikipedia: [Accuracy and precision](https://en.wikipedia.org/wiki/Accuracy_and_precision); [Bootstrapping (statistics)](https://en.wikipedia.org/wiki/Bootstrapping_(statistics)).
