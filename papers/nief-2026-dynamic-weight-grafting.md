# Nief et al., 2026: Dynamic weight grafting

Todd Nief, David Reber, Sean Richardson, Ari Holtzman. "Dynamic Weight Grafting: Localizing Finetuned Factual Knowledge in Transformers." ICLR 2026. https://arxiv.org/abs/2506.20746

## What they did

They fine-tune Llama 3, Pythia-2.8B, GPT2-XL and Gemma 1.1 on synthetic templated facts about fictional movies (1,000 facts, about 10,000 article and QA examples), plus a check on twenty Wikipedia articles about movies released after the models' cutoff. Dynamic weight grafting swaps fine-tuned weights into the pretrained model only at chosen token positions and components (attention output O, FFN, full attention) during generation, which isolates where a learned fact is used.

## Results we rely on

- Grafting only at the first-entity position and the last token nearly recovers full fine-tuning accuracy; grafting everywhere except those positions gives near-zero accuracy, like the pretrained model.
- Two pathways carry the fact: "enrichment" of the entity token with relation information, and "recall" at the last token. The recall pathway is localized to the attention output and FFN weights in the final layers.
- Pathway strength differs by model: recall is much stronger in Gemma and Llama 3 than in GPT2-XL and Pythia.

## For this project

They show that grafting can localize newly learned facts, which is knowledge in our sense, but they do not separate it from adapting to an output format. We graft by parameter, not by token position. Their results suggest checking whether our knowledge-ranked subset concentrates in late-layer O and FFN weights.
