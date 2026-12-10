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


def test_cloze_example_matches_the_evaluator_and_labels_only_the_gold_answer(tokenizer):
    from evaluate_model import cloze_tokens

    item = dict(ITEM, options=["Wrist joint", "  Radio-ulnar joints ", "Elbowjoint", "Midcarpaljont"])
    example = finetune.build_example(tokenizer, item, max_length=1024, training_format="cloze")
    prompt = prompts.cloze_prompt(item)
    continuation = prompts.cloze_continuations(item)[item["answer"]]
    prompt_ids, answer_ids, _ = cloze_tokens(tokenizer, prompt, continuation)
    assert tokenizer.decode(example["input_ids"]) == f"Question: {item['question']}\nAnswer: Radio-ulnar joints"
    assert len(answer_ids) > 1
    assert example["input_ids"] == prompt_ids + answer_ids
    assert example["labels"] == [-100] * len(prompt_ids) + answer_ids
    assert not example["truncated"]


def test_cloze_truncation_keeps_the_full_answer(tokenizer):
    from evaluate_model import cloze_tokens

    item = dict(ITEM, question="filler " * 400 + ITEM["question"])
    example = finetune.build_example(tokenizer, item, max_length=64, training_format="cloze")
    _, answer_ids, _ = cloze_tokens(tokenizer, prompts.cloze_prompt(item), " Radio-ulnar joints")
    text = tokenizer.decode(example["input_ids"])
    assert example["truncated"] and len(example["input_ids"]) <= 64
    assert text.startswith("Question: ")
    assert text.endswith(ITEM["question"] + "\nAnswer: Radio-ulnar joints")
    assert example["labels"] == [-100] * (len(example["input_ids"]) - len(answer_ids)) + answer_ids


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


def test_cloze_loss_and_accumulated_gradient_match_full_causal_cross_entropy():
    import torch

    model = tiny_qwen3()
    examples = [
        {"input_ids": [2, 3, 4], "labels": [-100, -100, 4]},
        {"input_ids": [5, 6, 7, 8, 9, 10], "labels": [-100, -100, -100, 8, 9, 10]},
    ]
    batch = finetune.collate_left_padded(examples, pad_id=0)
    full_logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                        position_ids=batch["position_ids"], use_cache=False).logits
    expected = torch.nn.functional.cross_entropy(full_logits[:, :-1].flatten(0, 1),
                                                 batch["labels"][:, 1:].flatten())
    loss, _, loss_sum, token_count = finetune.cloze_completion_loss(model, batch)
    assert int(token_count) == 4
    assert not loss_sum.requires_grad
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(loss_sum, expected.detach() * 4)

    expected.backward()
    expected_gradients = {name: p.grad.clone() for name, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    accumulated = 0.0
    for example in examples:
        micro_batch = finetune.collate_left_padded([example], pad_id=0)
        part, _, _, _ = finetune.cloze_completion_loss(model, micro_batch, num_items_in_batch=4)
        accumulated += float(part.detach())
        part.backward()
    assert accumulated == pytest.approx(float(expected.detach()))
    for name, p in model.named_parameters():
        torch.testing.assert_close(p.grad, expected_gradients[name], atol=1e-6, rtol=1e-5, msg=name)


def test_cloze_trainer_uses_the_effective_batch_token_count(tmp_path):
    import torch

    examples = [
        {"input_ids": [2, 3, 4], "labels": [-100, -100, 4]},
        {"input_ids": [5, 6, 7, 8, 9, 10], "labels": [-100, -100, -100, 8, 9, 10]},
    ]

    def train(micro_batch):
        model = tiny_qwen3()
        args = finetune.parse_args([
            "--train", "t", "--eval", "e", "--out", "o", "--training-format", "cloze",
            "--optimizer", "sgd", "--lr", "0.1", "--batch-size", "2",
            "--micro-batch", str(micro_batch), "--max-steps", "1",
        ])
        ta = finetune.training_arguments(args, tmp_path / str(micro_batch), 1, bf16=False, use_cpu=True,
                                         eval_strategy="no", dataloader_num_workers=0, max_grad_norm=0.0)
        trainer = finetune.make_trainer_class(training_format=args.training_format)(
            model=model, args=ta, train_dataset=examples,
            data_collator=lambda batch: finetune.collate_left_padded(batch, pad_id=0),
        )
        trainer.train()
        assert any("answer_loss" in log for log in trainer.state.log_history)
        return model

    full_batch, accumulated = train(micro_batch=2), train(micro_batch=1)
    for name, p in accumulated.named_parameters():
        torch.testing.assert_close(p, full_batch.get_parameter(name), atol=1e-6, rtol=1e-5, msg=name)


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
