"""Generate and execute R1Lang with the R1GPT programming checkpoint."""

import argparse
import re
from collections import defaultdict

import torch

from chat import BLOCK_SIZE, GPTLanguageModel
import r1lang as lang
import tokenizer_v2 as bpe


def prompt_ids(prompt):
    if bpe.vocab_size != lang.BASE:
        raise ValueError("R1Lang v1 requires the original R1GPT v2 tokenizer")
    prompt = prompt.strip()
    if re.fullmatch(r"[ABCabc123()+*/\s-]+", prompt):
        prompt = "".join(prompt.upper().split())
    if not prompt or len(prompt) > 256:
        raise ValueError("Expected a short programming prompt")
    tokens = bpe.encode(prompt)
    if bpe.decode(tokens) != prompt:
        raise ValueError("Prompt contains unsupported characters")
    if len(tokens) + 3 > BLOCK_SIZE:
        raise ValueError("Prompt too long for R1GPT")
    return tokens + [lang.IDS["CODE"]]


def load_model(path="r1code.pt"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("symbols") != lang.SYMBOLS:
        raise ValueError("Incompatible R1Lang instruction vocabulary")
    model = GPTLanguageModel(lang.VOCAB_SIZE)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


@torch.inference_mode()
def generate(model, prompts):
    """Greedy generation. Batch equal-length contexts without padding."""
    programs = [[] for prompt in prompts]
    groups = defaultdict(list)
    for index, prompt in enumerate(prompts):
        prefix = prompt_ids(prompt)
        groups[len(prefix)].append((index, prefix))
    for group in groups.values():
        active = group
        while active:
            if len(active[0][1]) >= BLOCK_SIZE:
                raise ValueError("Generated program exceeded the context window")
            logits, _ = model(torch.tensor([context for index, context in active]))
            pending = []
            for row, (index, context) in enumerate(active):
                program = programs[index]
                choices = lang.allowed_next(program)
                token = choices[logits[row, -1, choices].argmax().item()]
                program.append(token)
                if lang.allowed_next(program):
                    pending.append((index, context + [token]))
            active = pending
    return programs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", help='For example "(A+B)*C" or "sort X"')
    parser.add_argument("--program", action="store_true", help="Execute symbolic R1Lang directly")
    parser.add_argument("--checkpoint", default="r1code.pt")
    for name in ("a", "b", "c"):
        parser.add_argument("--" + name, type=int, default=0)
    parser.add_argument("--x", type=int, nargs="*", default=[])
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        if args.program:
            tokens = lang.encode(args.prompt)
        else:
            tokens = generate(load_model(args.checkpoint), [args.prompt])[0]
        print("R1Lang:", lang.decode(tokens))
        print("IDs:", tokens)
        print("Result:", lang.execute(tokens, a=args.a, b=args.b, c=args.c, x=args.x))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
