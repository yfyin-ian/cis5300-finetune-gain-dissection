# Yu et al., 2024: DARE, dropping and rescaling the fine-tuning update

Le Yu, Bowen Yu, Haiyang Yu, Fei Huang, Yongbin Li. "Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch." ICML 2024. https://arxiv.org/abs/2311.03099; code: https://github.com/yule-BUAA/MergeLM

## What they did

DARE drops each entry of the fine-tuning update at random with probability p and multiplies the kept entries by 1/(1 − p), which keeps the expected update unchanged. Nothing is retrained. They apply it to single fine-tuned models and as a step before merging several models.

- **Mask:** an independent random draw per entry. Their comparison, magnitude pruning, keeps the largest entries of the update within each tensor, not over the whole model (`model_merging_methods/mask_weights_utils.py`).
- **Eligible parameters:** every parameter of the decoder models; for BERT and RoBERTa on GLUE, everything but the classifier (`exclude_param_names_regex`).
- **Fine-tuned models:** released WizardLM, WizardMath and code models (Llama 2 or Code Llama, 7B to 70B), and BERT-base and RoBERTa-base that they fine-tune on eight GLUE tasks.
- **Metric:** the task score at each drop rate, next to the undropped model's score. There is no recovery relative to the base model.

## Results we rely on

- 90% of the update can be dropped without a significant loss, and 99% in some cases: WizardMath-70B still works at p = 0.99, WizardMath-7B and 13B fail (Section 4.2).
- Dropping without rescaling does worse, and the gap grows with p (Section 4.4).
- Random entries beat the largest entries in most cases. Rescaling the largest entries by 1/(1 − p) is worse than leaving them unscaled: at p = 0.7, magnitude pruning on the 7B models falls from 43.85 to 10.61 on AlpacaEval and from 46.70 to 0.37 on GSM8K (Section 4.5).
- DARE fails when the update is large: 10% dropped from WizardCoder-Python-13B taken relative to Llama 2 instead of Code Llama gives 0.0 (Section 4.6).

## For this project

The random rows of the rescaled grafts are DARE at p = 0.9 and 0.99. The scaled largest entries go further than their Section 4.5: their only factor for the largest entries is 1/(1 − p), which overshoots because those entries already carry much of the update. With the factor chosen on dev, the largest 1% at ×8 beat random 1% at ×100.
