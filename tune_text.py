"""Continue v2 training on WikiText and retain the lowest validation loss."""

import argparse
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as nnf

from chat import BLOCK_SIZE, GPTLanguageModel
import tokenizer_v2 as bpe


def windows():
    text = Path("wikitext.txt").read_text(encoding="utf-8")
    data = torch.tensor(bpe.encode(text), dtype=torch.long)
    boundary = int(0.9 * len(data))
    middle = int(0.95 * len(data))
    train = data[:boundary].unfold(0, BLOCK_SIZE + 1, 1)
    validation = data[boundary:middle].unfold(0, BLOCK_SIZE + 1, BLOCK_SIZE)
    test = data[middle:].unfold(0, BLOCK_SIZE + 1, BLOCK_SIZE)
    return train, validation, test


def loss_for(model, batch):
    logits, _ = model(batch[:, :-1])
    return nnf.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())


@torch.inference_mode()
def evaluate(model, data):
    model.eval()
    total = sum(loss_for(model, batch).item() * len(batch) for batch in data.split(32))
    return total / len(data)


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(1337)
    model = GPTLanguageModel(bpe.vocab_size)
    model.load_state_dict(torch.load(args.base, map_location="cpu", weights_only=True))
    print("Encoding WikiText with v2 BPE...", flush=True)
    training, validation, test = windows()
    validation = validation[::10]
    best = evaluate(model, validation)
    print(f"Base validation {best:.5f} on {len(validation)} windows", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=1e-5)
    best_step = 0
    start = time.monotonic()
    for step in range(1, args.steps + 1):
        model.train()
        batch = training[torch.randint(len(training), (args.batch_size,))]
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(model, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step % 200 == 0 or step == args.steps:
            score = evaluate(model, validation)
            elapsed = time.monotonic() - start
            print(f"step {step}  validation {score:.5f}  {elapsed:.1f}s", flush=True)
            if score < best:
                best, best_step = score, step
                temporary = args.output.with_suffix(".tmp")
                torch.save(model.state_dict(), temporary)
                temporary.replace(args.output)
    if not best_step:
        print("No improvement. Output unchanged.")
        return
    print(f"Best step {best_step}, test set {len(test) * BLOCK_SIZE} tokens", flush=True)
    for path in (args.base, args.output):
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        score = evaluate(model, test)
        print(f"{path}  test loss {score:.5f}  perplexity {math.exp(score):.3f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("r1gpt_v2.pt"))
    parser.add_argument("--output", type=Path, default=Path("r1gpt_text.pt"))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=0.00025)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    options = parser.parse_args()
    if options.output.resolve() == options.base.resolve():
        parser.error("Choose a separate output path to preserve the original checkpoint")
    train(options)
