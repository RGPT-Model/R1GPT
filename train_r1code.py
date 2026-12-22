"""Fine-tune R1GPT v2 to emit R1Lang instruction IDs."""

import argparse
import hashlib
import math
import random
import time
from pathlib import Path

import torch
from torch import nn

from chat import BLOCK_SIZE, GPTLanguageModel
import r1lang as lang
from r1code import prompt_ids
from r1data import ALGORITHMS, examples, split


def initialize(base):
    weights = torch.load(base, map_location="cpu", weights_only=True)
    model = GPTLanguageModel(lang.VOCAB_SIZE)
    for name, tensor in model.state_dict().items():
        original = weights[name]
        if name in ("token_embedding_table.weight", "lm_head.weight", "lm_head.bias"):
            tensor[:lang.BASE].copy_(original)
        else:
            tensor.copy_(original)
    for layer in model.modules():
        if isinstance(layer, nn.Dropout):
            layer.p = 0.05
    return model


def dataset(pairs):
    rows = []
    for prompt, program in pairs:
        prefix = prompt_ids(prompt)
        output = lang.encode(program)
        if len(prefix) + len(output) > BLOCK_SIZE:
            raise ValueError(f"Program exceeds context for {prompt!r}")
        tokens = torch.tensor(prefix + output)
        labels = torch.full_like(tokens, -100)
        labels[len(prefix) - 1:-1] = tokens[len(prefix):] - lang.BASE
        rows.append(torch.stack((tokens[:-1], labels[:-1]), dim=1))
    return nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=-100)


def loss_for(model, batch):
    inputs, labels = batch.unbind(-1)
    logits, _ = model(inputs.clamp_min(0))
    return nn.functional.cross_entropy(logits[:, :, lang.BASE:].flatten(0, 1), labels.flatten())


@torch.no_grad()
def evaluate(model, batches):
    model.eval()
    total = sum(loss_for(model, batch).item() * (batch[:, :, 1] != -100).sum().item()
                for batch in batches.split(64))
    return total / (batches[:, :, 1] != -100).sum().item()


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    model = initialize(args.base)
    pairs = list(examples())
    train_set = [(prompt, program) for prompt, program in pairs if split(program) == "train"]
    short = dataset([pair for pair in train_set if len(lang.encode(pair[1])) == 4])
    nested = dataset([pair for pair in train_set if len(lang.encode(pair[1])) > 4])
    validation = dataset([pair for pair in pairs if split(pair[1]) == "val"])
    algorithms = dataset(ALGORITHMS.items())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.steps, pct_start=0.08, cycle_momentum=False
    )
    print(f"{sum(param.numel() for param in model.parameters()):,} parameters, "
          f"{len(train_set)} arithmetic training prompts + {len(algorithms)} algorithms, "
          f"{len(validation)} validation prompts")
    base_hash = hashlib.sha256(args.base.read_bytes()).hexdigest()
    best = math.inf
    start = time.monotonic()
    for step in range(args.steps + 1):
        if step % 100 == 0 or step == args.steps:
            val_loss = evaluate(model, validation)
            algorithm_loss = evaluate(model, algorithms)
            print(f"step {step:4d}  val {val_loss:.6g}  algorithms (train) {algorithm_loss:.6g}"
                  f"  {time.monotonic() - start:.1f}s", flush=True)
            if step and val_loss < best:
                best = val_loss
                temporary = args.output.with_suffix(".tmp")
                torch.save({
                    "model": model.state_dict(), "symbols": lang.SYMBOLS,
                    "base_sha256": base_hash, "step": step, "validation_loss": best,
                    "seed": args.seed, "batch_size": args.batch_size,
                    "max_lr": args.lr, "steps": args.steps,
                }, temporary)
                temporary.replace(args.output)
        if step == args.steps:
            break
        model.train()
        if step % 10 == 0:
            batch = algorithms.repeat(2, 1, 1)
        else:
            pool = short if random.random() < 0.25 else nested
            batch = pool[torch.randint(len(pool), (args.batch_size,))]
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(model, batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
    print(f"Best validation loss {best:.6g} saved to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("r1gpt_v2.pt"))
    parser.add_argument("--output", type=Path, default=Path("r1code.pt"))
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--lr", type=float, default=0.0015)
    options = parser.parse_args()
    if options.output.resolve() == options.base.resolve():
        parser.error("The code checkpoint must be separate from the text model")
    train(options)
