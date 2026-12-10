"""Checks that fine-tuning examples match the evaluation prompt exactly.

CPU only; loads the Qwen3-1.7B tokenizer from the Hugging Face cache, no weights.
"""

import importlib.util
from pathlib import Path

import pytest

transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location("finetune", ROOT / "code" / "finetune.py")
finetune = importlib.util.module_from_spec(spec)
spec.loader.exec_module(finetune)
prompts = finetune.prompts

ITEM = {
    "id": "medmcqa-test",
    "source": "medmcqa",
    "question": "Supination and Pronation occurs at-",
    "options": ["Wrist joint", "Radio-ulnar joints", "Elbowjoint", "Midcarpaljont"],
    "answer": 1,
    "subject": "Anatomy",
}


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return transformers.AutoTokenizer.from_pretrained(finetune.MODEL)
    except OSError:
        pytest.skip("Qwen3-1.7B tokenizer not in the Hugging Face cache")


def test_input_is_eval_prompt_then_letter_and_im_end(tokenizer):
    example = finetune.build_example(tokenizer, ITEM, max_length=1024)
    prompt = prompts.mc_prompt(tokenizer, ITEM)
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    letter_id = tokenizer.convert_tokens_to_ids("B")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert example["input_ids"] == prompt_ids + [letter_id, im_end_id]
    assert example["labels"] == [-100] * len(prompt_ids) + [letter_id, im_end_id]
    assert not example["truncated"]
    # The chat template is applied once: one system-free user turn, one assistant turn.
    text = tokenizer.decode(example["input_ids"])
    assert text.count("<|im_start|>") == 2
    assert text.endswith("</think>\n\nB<|im_end|>")


def test_letters_are_single_tokens_32_to_35(tokenizer):
    ids = [finetune.completion_ids(tokenizer, dict(ITEM, answer=a))[0] for a in range(4)]
    assert ids == [32, 33, 34, 35]


def test_long_question_is_truncated_from_the_left(tokenizer):
    long_item = dict(ITEM, question="filler " * 400 + "Supination and Pronation occurs at-")
    example = finetune.build_example(tokenizer, long_item, max_length=128)
    assert example["truncated"]
    assert len(example["input_ids"]) <= 128
    text = tokenizer.decode(example["input_ids"])
    assert prompts.MC_INSTRUCTION in text
    assert "Supination and Pronation occurs at-" in text
    assert "D. Midcarpaljont" in text
    assert example["labels"][-2:] == example["input_ids"][-2:]
    assert all(label == -100 for label in example["labels"][:-2])


def test_collator_left_pads_and_puts_completion_last(tokenizer):
    short = finetune.build_example(tokenizer, ITEM, max_length=1024)
    longer = finetune.build_example(tokenizer, dict(ITEM, question=ITEM["question"] * 3, answer=3), max_length=1024)
    batch = finetune.collate_left_padded([short, longer], tokenizer.pad_token_id)
    pad = len(longer["input_ids"]) - len(short["input_ids"])
    assert pad > 0
    assert batch["input_ids"][0, :pad].tolist() == [tokenizer.pad_token_id] * pad
    assert batch["attention_mask"][0].tolist() == [0] * pad + [1] * len(short["input_ids"])
    assert batch["labels"][0, :pad].tolist() == [-100] * pad
    assert batch["position_ids"][0, pad:].tolist() == list(range(len(short["input_ids"])))
    # Only the last two positions of each row carry labels.
    assert (batch["labels"][:, :-2] == -100).all()
    assert batch["labels"][:, -2:].tolist() == [[33, 151645], [35, 151645]]


def tiny_qwen3():
    import torch

    config = transformers.Qwen3Config(
        vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    return transformers.Qwen3ForCausalLM(config).float()


def test_blocks_only_freezes_the_tied_embedding_and_final_norm():
    model = tiny_qwen3()
    frozen = finetune.freeze_outside_blocks(model)
    assert frozen == ["model.embed_tokens.weight", "model.norm.weight"]
    assert model.lm_head.weight is model.model.embed_tokens.weight
    assert all(p.requires_grad == n.startswith("model.layers.") for n, p in model.named_parameters())


def test_weight_decay_skips_norm_weights():
    model = tiny_qwen3()
    finetune.freeze_outside_blocks(model)
    groups = finetune.decay_groups(model)
    assert all(n.endswith("_proj.weight") for n in groups["decay"])
    assert groups["no_decay"] and all("norm" in n for n in groups["no_decay"])
    assert len(groups["decay"]) == 2 * 7  # q, k, v, o, gate, up, down per layer


def test_default_arguments_reproduce_the_adamw_run(tmp_path):
    args = finetune.parse_args(["--train", "t", "--eval", "e", "--out", "o"])
    ta = finetune.training_arguments(args, tmp_path, steps_per_epoch=2103)
    assert (ta.optim, ta.lr_scheduler_type, ta.warmup_steps, ta.learning_rate, ta.weight_decay) == (
        "adamw_torch", "cosine", 64, 1e-5, 0.0)
    assert ta.max_grad_norm == 1.0 and ta.bf16
    args = finetune.parse_args(["--train", "t", "--eval", "e", "--out", "o", "--optimizer", "sgd", "--lr", "1e-2"])
    ta = finetune.training_arguments(args, tmp_path, steps_per_epoch=2103)
    assert (ta.optim, ta.lr_scheduler_type, ta.warmup_steps) == ("sgd", "constant", 0)


def test_sgd_training_never_changes_frozen_tensors(tmp_path):
    import torch

    model = tiny_qwen3()
    finetune.freeze_outside_blocks(model)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    examples = []
    for i in range(8):
        ids = [(7 * i + j) % 60 for j in range(6)] + [32 + i % 4, 63]
        examples.append({"input_ids": ids, "labels": [-100] * 6 + ids[-2:]})
    args = finetune.parse_args(["--train", "t", "--eval", "e", "--out", "o", "--optimizer", "sgd", "--lr", "0.5",
                                "--weight-decay", "1e-4", "--batch-size", "4", "--micro-batch", "4",
                                "--max-steps", "3"])
    ta = finetune.training_arguments(args, tmp_path, 2, bf16=False, use_cpu=True, eval_strategy="no",
                                     dataloader_num_workers=0)
    trainer = finetune.make_trainer_class()(
        model=model, args=ta, train_dataset=examples,
        data_collator=lambda batch: finetune.collate_left_padded(batch, 0),
    )
    trainer.train()
    after = dict(model.named_parameters())
    assert torch.equal(after["model.embed_tokens.weight"], before["model.embed_tokens.weight"])
    assert torch.equal(after["model.norm.weight"], before["model.norm.weight"])
    assert not torch.equal(after["model.layers.0.mlp.up_proj.weight"], before["model.layers.0.mlp.up_proj.weight"])
    assert type(trainer.optimizer.optimizer if hasattr(trainer.optimizer, "optimizer") else trainer.optimizer).__name__ == "SGD"


def test_save_steps_writes_bf16_snapshots_without_touching_fp32_weights(tmp_path):
    import torch

    assert finetune.parse_steps(None) == [] and finetune.parse_steps("4,2,2") == [2, 4]
    model = tiny_qwen3()
    examples = []
    for i in range(8):
        ids = [(5 * i + j) % 60 for j in range(6)] + [32 + i % 4, 63]
        examples.append({"input_ids": ids, "labels": [-100] * 6 + ids[-2:]})
    args = finetune.parse_args(["--train", "t", "--eval", "e", "--out", "o", "--lr", "1e-2",
                                "--batch-size", "4", "--micro-batch", "2", "--max-steps", "3"])
    ta = finetune.training_arguments(args, tmp_path, 2, bf16=False, use_cpu=True, eval_strategy="no",
                                     dataloader_num_workers=0)
    trainer = finetune.make_trainer_class()(
        model=model, args=ta, train_dataset=examples,
        data_collator=lambda batch: finetune.collate_left_padded(batch, 0),
    )
    saved = {}

    class Record(transformers.TrainerCallback):
        def on_step_end(self, args, state, control, model=None, **kwargs):
            saved[state.global_step] = {n: p.detach().clone() for n, p in model.state_dict().items()}

    trainer.add_callback(finetune.make_snapshot_callback([1, 3], tmp_path, tokenizer=None))
    trainer.add_callback(Record())
    trainer.train()

    assert sorted(p.name for p in (tmp_path / "steps").iterdir()) == ["step-1", "step-3"]
    assert all(p.dtype == torch.float32 for p in model.parameters())
    for step in (1, 3):
        snapshot = transformers.Qwen3ForCausalLM.from_pretrained(tmp_path / "steps" / f"step-{step}",
                                                                 dtype=torch.bfloat16)
        for name, tensor in snapshot.state_dict().items():
            assert tensor.dtype == torch.bfloat16
            assert torch.equal(tensor, saved[step][name].to(torch.bfloat16)), name
    # The snapshot after step 1 differs from the final weights: training went on.
    first = transformers.Qwen3ForCausalLM.from_pretrained(tmp_path / "steps" / "step-1", dtype=torch.bfloat16)
    assert not torch.equal(first.model.layers[0].mlp.up_proj.weight,
                           model.model.layers[0].mlp.up_proj.weight.detach().to(torch.bfloat16))


def test_snapshots_do_not_change_the_training_run(tmp_path):
    import torch

    def run(callbacks_dir):
        model = tiny_qwen3()
        examples = [{"input_ids": [(3 * i + j) % 60 for j in range(6)] + [32 + i % 4, 63],
                     "labels": [-100] * 6 + [32 + i % 4, 63]} for i in range(8)]
        args = finetune.parse_args(["--train", "t", "--eval", "e", "--out", "o", "--lr", "1e-2",
                                    "--batch-size", "4", "--micro-batch", "4", "--max-steps", "4"])
        ta = finetune.training_arguments(args, tmp_path / "log", 2, bf16=False, use_cpu=True,
                                         eval_strategy="no", dataloader_num_workers=0)
        trainer = finetune.make_trainer_class()(
            model=model, args=ta, train_dataset=examples,
            data_collator=lambda batch: finetune.collate_left_padded(batch, 0),
        )
        if callbacks_dir is not None:
            trainer.add_callback(finetune.make_snapshot_callback([1, 2, 3], callbacks_dir, tokenizer=None))
        trainer.train()
        return {n: p.detach().clone() for n, p in model.named_parameters()}

    plain, with_snapshots = run(None), run(tmp_path / "out")
    assert all(torch.equal(plain[n], with_snapshots[n]) for n in plain)


# ---------------------------------------------------------------------------
# Training objectives
# ---------------------------------------------------------------------------

EXPLANATION = "Supination and pronation take place at the superior and inferior radio-ulnar joints."


def test_letters_example_has_the_same_input_and_a_label_on_the_letter_only(tokenizer):
    completion = finetune.build_example(tokenizer, ITEM, max_length=1024)
    letters = finetune.build_example(tokenizer, ITEM, max_length=1024, objective="letters")
    assert letters["input_ids"] == completion["input_ids"]
    assert letters["labels"] == completion["labels"][:-1] + [-100]
    assert [x for x in letters["labels"] if x != -100] == [33]


def test_default_examples_are_the_completion_examples(tokenizer):
    items = [ITEM, dict(ITEM, answer=3)]
    examples, _ = finetune.build_examples(tokenizer, items, 1024)
    assert examples == [finetune.build_example(tokenizer, item, 1024) for item in items]
    assert all(e["labels"][-2:] == e["input_ids"][-2:] for e in examples)


def test_answer_text_example_is_the_cloze_tokenization_of_the_gold_option(tokenizer):
    import evaluate_model

    example = finetune.build_answer_text_example(tokenizer, ITEM, max_length=1024)
    prompt_ids, cont_ids, fell_back = evaluate_model.cloze_tokens(
        tokenizer, prompts.cloze_prompt(ITEM), prompts.cloze_continuations(ITEM)[ITEM["answer"]])
    assert not fell_back and not example["truncated"]
    assert example["input_ids"] == prompt_ids + cont_ids
    assert example["labels"] == [-100] * len(prompt_ids) + cont_ids
    assert tokenizer.decode(example["input_ids"]) == "Question: Supination and Pronation occurs at-\nAnswer: Radio-ulnar joints"
    assert tokenizer.decode(cont_ids) == " Radio-ulnar joints"


def test_long_answer_text_question_is_truncated_from_the_left(tokenizer):
    long_item = dict(ITEM, question="filler " * 400 + "Supination and Pronation occurs at-")
    example = finetune.build_answer_text_example(tokenizer, long_item, max_length=64)
    assert example["truncated"] and len(example["input_ids"]) <= 64
    text = tokenizer.decode(example["input_ids"])
    assert text.endswith("Supination and Pronation occurs at-\nAnswer: Radio-ulnar joints")
    labeled = [x for x in example["labels"] if x != -100]
    assert tokenizer.decode(labeled) == " Radio-ulnar joints"


def test_letter_explanation_example_without_explanation_is_the_completion_example(tokenizer):
    completion = finetune.build_example(tokenizer, ITEM, max_length=1024)
    for missing in (None, ""):
        example = finetune.build_letter_explanation_example(tokenizer, ITEM, 1024, missing, 256)
        assert example["input_ids"] == completion["input_ids"]
        assert example["labels"] == completion["labels"]
        assert example["explanation_tokens"] is None and not example["cut"]


def test_letter_explanation_example_puts_labels_on_letter_explanation_and_im_end(tokenizer):
    example = finetune.build_letter_explanation_example(tokenizer, ITEM, 1024, EXPLANATION, 256)
    prompt_ids = finetune.prompt_ids(tokenizer, ITEM)
    text_ids = tokenizer.encode("\n" + EXPLANATION, add_special_tokens=False)
    target = [33] + text_ids + [finetune.IM_END_ID]
    assert example["input_ids"] == prompt_ids + target
    assert example["labels"] == [-100] * len(prompt_ids) + target
    assert example["explanation_tokens"] == len(text_ids) and not example["cut"]
    assert tokenizer.decode(example["input_ids"][len(prompt_ids):]) == "B\n" + EXPLANATION + "<|im_end|>"


def test_cut_explanation_has_no_im_end(tokenizer):
    text_ids = tokenizer.encode("\n" + EXPLANATION, add_special_tokens=False)
    cut = finetune.build_letter_explanation_example(tokenizer, ITEM, 1024, EXPLANATION, 5)
    prompt_ids = finetune.prompt_ids(tokenizer, ITEM)
    assert cut["cut"] and cut["explanation_tokens"] == len(text_ids)
    assert cut["input_ids"] == prompt_ids + [33] + text_ids[:5]
    assert finetune.IM_END_ID not in cut["input_ids"][len(prompt_ids):]
    assert cut["labels"] == [-100] * len(prompt_ids) + [33] + text_ids[:5]
    # Exactly at the limit is not cut.
    exact = finetune.build_letter_explanation_example(tokenizer, ITEM, 1024, EXPLANATION, len(text_ids))
    assert not exact["cut"] and exact["input_ids"][-1] == finetune.IM_END_ID


def test_letter_explanation_stats(tokenizer):
    items = [ITEM, dict(ITEM, id="medmcqa-other"), dict(ITEM, id="medmcqa-third")]
    explanations = {"medmcqa-test": EXPLANATION, "medmcqa-third": "Short."}
    _, stats = finetune.build_examples(tokenizer, items, 1024, objective="letter-explanation",
                                       explanations=explanations, max_explanation_tokens=4)
    assert stats["with_explanation"] == 2 and stats["cut"] == 1
    assert stats["explanation_tokens"]["max"] == len(tokenizer.encode("\n" + EXPLANATION, add_special_tokens=False))


def test_explanations_are_whitespace_collapsed_and_empty_means_none():
    assert finetune.clean_explanation("  a\n\n b\t c  ") == "a b c"
    assert finetune.clean_explanation(" \n ") is None
    assert finetune.clean_explanation(None) is None
    assert finetune.clean_explanation("Ans. is 'a' i.e., (A) 5 mg") == "Ans. is 'a' i.e., (A) 5 mg"


def tiny_rows(targets_per_row, seed=0):
    """Fake examples for the tiny model: a prompt of varying length, then the target tokens labeled."""
    import random

    rng = random.Random(seed)
    examples = []
    for i, target in enumerate(targets_per_row):
        prompt = [rng.randrange(1, 60) for _ in range(4 + 3 * i % 7)]
        examples.append({"input_ids": prompt + target, "labels": [-100] * len(prompt) + target})
    return examples


def full_logits(model, batch):
    """Plain forward over every position: logits[:, t] predicts token t + 1."""
    return model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                 position_ids=batch["position_ids"]).logits.float()


def test_letters_loss_is_the_four_way_loss_and_monitors_the_full_vocabulary_loss():
    import torch
    import torch.nn.functional as F

    model = tiny_qwen3()
    examples = tiny_rows([[32 + i % 4, 63] for i in range(5)])
    for e in examples:
        e["labels"][-1] = -100
    batch = finetune.collate_left_padded(examples, 0)
    loss, _, sums = finetune.objective_loss("letters", model, batch)
    logits = full_logits(model, batch)
    letter_logits, end_logits = logits[:, -3], logits[:, -2]
    letters = torch.tensor([e["input_ids"][-2] for e in examples])
    torch.testing.assert_close(loss, F.cross_entropy(letter_logits[:, 32:36], letters - 32))
    total, count = sums["letter_full_vocab_loss"]
    torch.testing.assert_close(total / count, F.cross_entropy(letter_logits, letters))
    total, count = sums["im_end_loss"]
    torch.testing.assert_close(total / count, F.cross_entropy(end_logits, torch.full((5,), 63)))
    total, count = sums["letter_acc"]
    assert total.item() == (letter_logits[:, 32:36].argmax(-1) == letters - 32).sum().item() and count.item() == 5


def test_answer_text_loss_equals_cross_entropy_on_the_full_logits():
    import torch
    import torch.nn.functional as F

    model = tiny_qwen3()
    examples = tiny_rows([[5], [7, 8, 9], [10, 11], [12, 13, 14, 15, 16]])
    batch = finetune.collate_left_padded(examples, 0)
    loss, _, per_token = finetune.answer_text_loss(model, batch)
    logits = full_logits(model, batch)
    expected = F.cross_entropy(logits[:, :-1].reshape(-1, 64), batch["labels"][:, 1:].reshape(-1), ignore_index=-100)
    torch.testing.assert_close(loss, expected)
    assert per_token.shape == (11,)
    # With num_items the sum is divided by it (the accumulated batch's token count).
    torch.testing.assert_close(finetune.answer_text_loss(model, batch, num_items=22)[0], expected / 2)


def test_letter_explanation_loss_weights_letter_and_rest_half_each_per_row(monkeypatch):
    import torch
    import torch.nn.functional as F

    monkeypatch.setattr(finetune, "IM_END_ID", 63)
    model = tiny_qwen3()
    targets = [[32, 63], [33, 3, 4, 5, 63], [34, 6, 7, 8, 9, 10], [35, 63]]  # third row: cut, no <|im_end|>
    examples = tiny_rows(targets)
    batch = finetune.collate_left_padded(examples, 0)
    loss, _, stats = finetune.letter_explanation_loss(model, batch)
    logits = full_logits(model, batch)
    rows = []
    for r, target in enumerate(targets):
        k = len(target)
        ce = F.cross_entropy(logits[r, -k - 1:-1], torch.tensor(target), reduction="none")
        rows.append(0.5 * ce[0] + 0.5 * ce[1:].mean())
    torch.testing.assert_close(loss, torch.stack(rows).mean())
    assert stats["rest_is_im_end"].tolist() == [True, False, False, False, True] + [False] * 5 + [True]
    # Rows without explanation give the completion loss exactly.
    plain = finetune.collate_left_padded([examples[0], examples[3]], 0)
    torch.testing.assert_close(finetune.letter_explanation_loss(model, plain)[0],
                               finetune.completion_loss(model, plain)[0])


def train_once(objective, examples, micro_batch, tmp_path):
    """One SGD step on a fresh tiny model; returns the weights after it."""
    model = tiny_qwen3()
    args = finetune.parse_args(["--train", "t", "--eval", "e", "--out", "o", "--optimizer", "sgd", "--lr", "0.5",
                                "--batch-size", str(len(examples)), "--micro-batch", str(micro_batch),
                                "--max-steps", "1", "--objective", objective])
    ta = finetune.training_arguments(args, tmp_path / f"{objective}-{micro_batch}", 1, bf16=False, use_cpu=True,
                                     eval_strategy="no", dataloader_num_workers=0, max_grad_norm=1e9)
    trainer = finetune.make_trainer_class(objective)(
        model=model, args=ta, train_dataset=examples,
        data_collator=lambda batch: finetune.collate_left_padded(batch, 0),
    )
    trainer.train()
    return {n: p.detach().clone() for n, p in model.named_parameters()}, trainer


@pytest.mark.parametrize("objective", ["letters", "answer-text", "letter-explanation"])
def test_gradient_accumulation_gives_the_mean_over_the_effective_batch(objective, tmp_path, monkeypatch):
    import torch

    monkeypatch.setattr(finetune, "IM_END_ID", 63)
    if objective == "letters":
        examples = tiny_rows([[32 + i % 4, 63] for i in range(4)])
        for e in examples:
            e["labels"][-1] = -100
    else:
        # Unequal token counts per micro-batch, so a per-micro-batch mean would differ.
        examples = tiny_rows([[32, 63], [33, 3, 4, 5, 6, 7, 63], [34, 6, 63], [35, 63]])
    whole, _ = train_once(objective, examples, 4, tmp_path)
    accumulated, trainer = train_once(objective, examples, 2, tmp_path)
    for name in whole:
        torch.testing.assert_close(accumulated[name], whole[name], rtol=1e-4, atol=1e-6)
    log = trainer.state.log_history[0]
    assert "loss" in log
    expected_fields = {"letters": ["letter_loss", "letter_acc", "letter_full_vocab_loss", "im_end_loss"],
                       "answer-text": ["token_loss"],
                       "letter-explanation": ["letter_loss", "letter_acc", "explanation_loss", "im_end_loss"]}
    assert all(field in log for field in expected_fields[objective])


def test_letters_loss_in_learn_graft_mask_is_the_finetune_one():
    spec = importlib.util.spec_from_file_location("learn_graft_mask", ROOT / "code" / "learn_graft_mask.py")
    lgm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lgm)
    assert lgm.letter_loss.__qualname__ == "letter_loss" and lgm.letter_loss.__module__ == "finetune"


def test_default_objective_uses_the_completion_trainer():
    args = finetune.parse_args(["--train", "t", "--eval", "e", "--out", "o"])
    assert args.objective == "completion" and args.max_explanation_tokens == 256
    assert finetune.make_trainer_class().__name__ == "CompletionTrainer"
    assert finetune.make_trainer_class("letters").__name__ == "ObjectiveTrainer"


@pytest.mark.parametrize("objective", ["letters", "answer-text", "letter-explanation"])
def test_eval_loss_is_the_objective_loss_on_the_eval_set(objective, tmp_path, monkeypatch):
    import torch

    monkeypatch.setattr(finetune, "IM_END_ID", 63)
    if objective == "letters":
        examples = tiny_rows([[32 + i % 4, 63] for i in range(4)])
        for e in examples:
            e["labels"][-1] = -100
    else:
        examples = tiny_rows([[32, 63], [33, 3, 4, 5, 6, 7, 63], [34, 6, 63], [35, 63]])
    model = tiny_qwen3()
    args = finetune.parse_args(["--train", "t", "--eval", "e", "--out", "o", "--micro-batch", "2",
                                "--batch-size", "4", "--objective", objective])
    ta = finetune.training_arguments(args, tmp_path, 1, bf16=False, use_cpu=True, dataloader_num_workers=0,
                                     per_device_eval_batch_size=4)
    trainer = finetune.make_trainer_class(objective)(
        model=model, args=ta, eval_dataset=examples,
        data_collator=lambda batch: finetune.collate_left_padded(batch, 0),
    )
    metrics = trainer.evaluate()
    with torch.no_grad():
        expected = finetune.objective_loss(objective, model, finetune.collate_left_padded(examples, 0))[0]
    assert metrics["eval_loss"] == pytest.approx(expected.item(), rel=1e-5)
