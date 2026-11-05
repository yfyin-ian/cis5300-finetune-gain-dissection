# Ilharco et al., 2023: Editing models with task arithmetic

Gabriel Ilharco, Marco Tulio Ribeiro, Mitchell Wortsman, Suchin Gururangan, Ludwig Schmidt, Hannaneh Hajishirzi, Ali Farhadi. ICLR 2023. https://arxiv.org/abs/2212.04089

## What they did

They define a task vector as fine-tuned weights minus pretrained weights and edit models by adding or negating these vectors.

## Results we rely on

- Negating a task vector lowers performance on that task with little effect on control tasks.
- Adding several task vectors improves several tasks at once.
- For tasks related by an analogy, combining three task vectors improves the fourth without its training data.

## For this project

The weight update $\theta_{\text{ft}} - \theta_{\text{pre}}$ is the task vector; grafting adds a masked part of it back to the base model. Their results support treating parts of the update as separable edits.
