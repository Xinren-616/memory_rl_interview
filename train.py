"""运行 LoRA SFT、GRPO 和重新加载后的生成评估。"""

import argparse
import importlib.metadata
import json
from collections import defaultdict
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed
from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

from data import DATA, write_jsonl

EOS = "<|im_end|>"
SEED = 42
MAX_COMPLETION = 64
DEFAULT_MODEL = "/home/zxr/qwen_sft_interview/models/Qwen2.5-0.5B-Instruct"


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key: {key}")
        result[key] = value
    return result


def parse_answer(text):
    try:
        obj = json.loads(text, object_pairs_hook=unique_keys)
    except ValueError:
        return None
    if not isinstance(obj, dict) or set(obj) != {"answer", "evidence"}:
        return None
    if any(value is not None and not isinstance(value, str) for value in obj.values()):
        return None
    return obj


def grade(text, gold_answer, gold_evidence):
    obj = parse_answer(text)
    valid = obj is not None
    answer_ok = valid and obj["answer"] == gold_answer
    joint_ok = answer_ok and obj["evidence"] == gold_evidence
    return valid, answer_ok, joint_ok


def reward(completions, completion_ids, answer, evidence, id, log_extra, **kwargs):
    flags = [
        grade(messages[0]["content"], value, record)
        for messages, value, record in zip(completions, answer, evidence, strict=True)
    ]
    log_extra("sample_id", id)
    log_extra("gold_answer", answer)
    log_extra("gold_evidence", evidence)
    log_extra("generation_tokens", [len(ids) for ids in completion_ids])
    log_extra("format_ok", [valid for valid, _, _ in flags])
    log_extra("answer_ok", [answer_ok for _, answer_ok, _ in flags])
    log_extra("joint_ok", [joint_ok for _, _, joint_ok in flags])
    return [1.0 if joint else 0.70 if answer_ok else 0.05 if valid else 0.0
            for valid, answer_ok, joint in flags]


def dtype_for(device):
    if device == "cpu":
        return torch.float32
    if not torch.cuda.is_available():
        raise SystemExit(
            "PyTorch cannot see CUDA in this process. Run from the GPU terminal "
            "and check torch.cuda.is_available()."
        )
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def tokenizer_for(args, source=None):
    tokenizer = AutoTokenizer.from_pretrained(source or args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_base(args):
    return AutoModelForCausalLM.from_pretrained(
        args.model, dtype=args.dtype, attn_implementation="sdpa"
    )


def read_split(split):
    path = DATA / f"{split}.jsonl"
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Run python data.py first.")
    return load_dataset("json", data_files=str(path), split="train")


def common_config(args):
    return {
        "output_dir": str(args.output),
        "use_cpu": args.device == "cpu",
        "dataloader_pin_memory": args.device == "cuda",
        "bf16": args.dtype == torch.bfloat16,
        "fp16": args.dtype == torch.float16,
        "gradient_checkpointing": False,
        "seed": SEED,
        "data_seed": SEED,
        "report_to": "none",
        "logging_steps": 1,
        "save_strategy": "steps",
        "save_steps": min(25, args.steps) if args.steps else 25,
        "save_total_limit": 2,
    }


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_training(args, trainer, tokenizer):
    trainer.model.print_trainable_parameters()
    config = trainer.args.to_dict()
    versions = {
        name: importlib.metadata.version(name)
        for name in ("torch", "transformers", "trl", "peft", "datasets", "accelerate")
    }
    write_json(args.output / "config.json", {
        "config": config, "versions": versions, "model": args.model, "device": args.device
    })
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    adapter = args.output / "adapter"
    trainer.save_model(str(adapter))
    tokenizer.save_pretrained(str(adapter))
    metrics = result.metrics
    if args.device == "cuda":
        metrics["peak_torch_allocated_bytes"] = torch.cuda.max_memory_allocated()
    write_json(args.output / "metrics.json", metrics)
    write_json(args.output / "history.json", trainer.state.log_history)
    print(f"Adapter saved to {adapter}")


def sft(args):
    tokenizer = tokenizer_for(args)
    trainer = SFTTrainer(
        model=load_base(args),
        processing_class=tokenizer,
        train_dataset=read_split("sft"),
        args=SFTConfig(
            **common_config(args),
            max_steps=args.steps or -1,
            num_train_epochs=2,
            max_length=512,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            learning_rate=1e-4,
            completion_only_loss=True,
            packing=False,
            eos_token=EOS,
        ),
        peft_config=LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
        ),
    )
    batch = trainer.data_collator([trainer.train_dataset[0]])
    positions = [
        {"token_id": token, "token": tokenizer.convert_ids_to_tokens(token), "label": label}
        for token, label in zip(batch["input_ids"][0].tolist(), batch["labels"][0].tolist(), strict=True)
    ]
    if not any(row["label"] == -100 for row in positions) or all(row["label"] == -100 for row in positions):
        raise RuntimeError("Expected both masked prompt tokens and supervised completion tokens.")
    write_json(args.output / "loss_mask.json", positions)
    save_training(args, trainer, tokenizer)


def grpo(args):
    tokenizer = tokenizer_for(args, args.sft_adapter)
    model = PeftModel.from_pretrained(load_base(args), args.sft_adapter, is_trainable=True)
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=read_split("rl"),
        reward_funcs=reward,
        args=GRPOConfig(
            **common_config(args),
            max_steps=args.steps,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            num_generations=4,
            num_iterations=1,
            max_completion_length=MAX_COMPLETION,
            temperature=0.9,
            beta=0.0,
            loss_type="grpo",
            scale_rewards="group",
            learning_rate=1e-5,
            use_vllm=False,
            log_completions=True,
            num_completions_to_print=0,
        ),
    )
    save_training(args, trainer, tokenizer)


def predict(args, dataset, adapter):
    tokenizer = tokenizer_for(args, adapter)
    model = load_base(args)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.to(args.device).eval()
    generation = GenerationConfig(
        do_sample=False, max_new_tokens=MAX_COMPLETION,
        bos_token_id=tokenizer.bos_token_id, pad_token_id=tokenizer.pad_token_id,
        eos_token_id=model.generation_config.eos_token_id or tokenizer.eos_token_id,
    )
    model.generation_config = generation
    eos = generation.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    for start in range(0, len(dataset), args.batch_size):
        batch = dataset.select(range(start, min(start + args.batch_size, len(dataset))))
        inputs = tokenizer.apply_chat_template(
            list(batch["prompt"]), add_generation_prompt=True, tokenize=True,
            padding=True, return_dict=True, return_tensors="pt",
        ).to(args.device)
        with torch.inference_mode():
            sequences = model.generate(**inputs, generation_config=generation)
        for row, full in zip(batch, sequences.tolist(), strict=True):
            ids = full[inputs["input_ids"].shape[1]:]
            eos_at = next((i for i, token in enumerate(ids) if token in eos_ids), None)
            terminated = eos_at is not None
            text = tokenizer.decode(ids, skip_special_tokens=True)
            valid, answer_ok, joint_ok = grade(text, row["answer"], row["evidence"])
            yield {
                "id": row["id"], "case_type": row["case_type"], "answer": row["answer"],
                "evidence": row["evidence"], "output": text, "valid": valid, "answer_ok": answer_ok,
                "joint_ok": joint_ok, "generated_tokens": eos_at + 1 if terminated else len(ids),
                "truncated": not terminated and len(ids) >= MAX_COMPLETION,
            }


def evaluate(args):
    rows = read_split(args.split)
    if args.limit:
        rows = rows.select(range(min(args.limit, len(rows))))
    if args.device == "cpu" and args.batch_size > 4:
        args.batch_size = 4

    summary = {}
    for name, adapter in (("base", None), ("sft", args.sft_adapter), ("grpo", args.grpo_adapter)):
        print(f"Evaluating {name} on {args.split} ({len(rows)} examples)", flush=True)
        predictions = list(predict(args, rows, adapter))
        write_jsonl(args.output / f"{args.split}_{name}.jsonl", predictions)
        cases = defaultdict(lambda: {"joint_correct": 0, "total": 0})
        for row in predictions:
            counts = cases[row["case_type"]]
            counts["joint_correct"] += row["joint_ok"]
            counts["total"] += 1
        summary[name] = {
            "total": len(predictions),
            "json_valid": sum(row["valid"] for row in predictions),
            "answer_correct": sum(row["answer_ok"] for row in predictions),
            "joint_correct": sum(row["joint_ok"] for row in predictions),
            "mean_generated_tokens": sum(row["generated_tokens"] for row in predictions) / len(predictions),
            "truncated": sum(row["truncated"] for row in predictions),
            "by_case": dict(cases),
        }
    write_json(args.output / f"{args.split}_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("check", "sft", "grpo", "eval"):
        sub = commands.add_parser(command)
        sub.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        sub.add_argument("--model", default=DEFAULT_MODEL)
        if command != "check":
            sub.add_argument("--output", type=Path, required=True)
        if command in ("sft", "grpo"):
            sub.add_argument("--steps", type=positive_int, default=50 if command == "grpo" else None)
        if command in ("grpo", "eval"):
            sub.add_argument("--sft-adapter", type=Path, required=True)
        if command == "eval":
            sub.add_argument("--grpo-adapter", type=Path, required=True)
            sub.add_argument("--split", choices=("dev", "test", "ood"), default="dev")
            sub.add_argument("--limit", type=positive_int)
            sub.add_argument("--batch-size", type=positive_int, default=8)
    args = parser.parse_args()
    args.dtype = dtype_for(args.device)
    if args.command == "check":
        print(f"Device: {args.device}, dtype: {args.dtype}, model: {args.model}")
        if args.device == "cuda":
            print(f"GPU: {torch.cuda.get_device_name()}")
            sample = torch.ones((2, 2), device="cuda", dtype=args.dtype)
            print(f"CUDA matrix multiply: {(sample @ sample)[0, 0].item()}")
        return
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    set_seed(SEED)
    args.output.mkdir(parents=True, exist_ok=True)
    {"sft": sft, "grpo": grpo, "eval": evaluate}[args.command](args)


if __name__ == "__main__":
    main()
