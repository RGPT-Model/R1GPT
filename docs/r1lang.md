# R1Lang v1

R1Lang is a small instruction language for R1GPT. The model reads a prompt with the original 783-token BPE vocabulary. A `CODE` delimiter (ID 783) switches prediction to the instruction vocabulary. Each generated ID represents one symbol. For example, the model can generate the following program for `(A+B)*C`.

```text
RET MUL ADD A B C
784 793 791 800 801 802
```

The parser reads prefix expressions. Here `ADD` consumes `A` and `B`, then `MUL` consumes their sum and `C`. Each generation step masks the logits to the instructions allowed at that position. For instance, after `SET` the model can only choose a writable register. The interpreter executes the resulting syntax tree directly. It has no file, network, process or Python evaluation instructions.

## Try it

Run from the repository root with Python 3.10+ and PyTorch 2.x.

```bash
python r1code.py "multiply A by B" --a 6 --b 7
python r1code.py "sum X" --x 1 2 3
python r1code.py "find A in X" --a 20 --x 10 20 30
python r1code.py "binary search" --a 8 --x 1 2 5 8 13
python r1code.py "sort X" --x 7 -2 1 7
python r1code.py --program "SET I 0 WHILE LT I A SET I ADD I 1 END RET I" --a 5
```

The last command runs a hand-written program. Use `--program` to bypass prediction. Unspecified scalar inputs default to zero and the array defaults to empty. Searches return a zero-based index or `-1`. Binary search assumes ascending input and can return any matching index.

## Instruction reference

The ordered [symbol list](../r1lang.py) defines the ID mapping. A program is a sequence of statements ending in a top-level return. Whitespace separates symbols. Each program has a single implicit entry point.

| Form | Meaning |
| --- | --- |
| `A B C` | Read-only signed 64-bit input integers |
| `X` | Private copy of the input integer array |
| `I J K T` | Integer registers initialized to zero |
| `-1 0 1 2 3` | Integer constants |
| `ADD a b`, `SUB a b`, `MUL a b`, `DIV a b` | Integer operations, with division rounded down |
| `LEN X`, `GET X i` | Array length and indexed read |
| `EQ a b`, `LT a b`, `LE a b` | Boolean comparisons for conditions |
| `SET I a`, `PUT i a` | Write a register or element of X |
| `IF condition ... ELSE ... END` | Branch, with optional else block |
| `WHILE condition ... END` | Repeat while the condition holds |
| `RET a`, `RET X` | Return an integer or array immediately |

The interpreter rejects invalid programs, out-of-range indices, overflow and division by zero. Defaults are 128 instructions, 1,024 array elements and 100,000 execution steps counting statements and expression nodes. The model has a tighter 64-token budget including the prompt. A valid program can still compute the wrong answer.

## Training and evaluation

```bash
python -m unittest -v test_r1lang
python train_r1code.py --output experiment.pt
python r1code.py "(A+B)*C" --checkpoint experiment.pt --a 5 --b 3 --c 2
```

The programming model has 1,008,941 parameters. Fine-tuning starts from v2, extends the token embedding and output projection by 30 rows, and trains all layers with dropout 0.05. Loss is calculated only on program positions over the extended instruction rows. The released run used AdamW, a peak learning rate of 0.0015, batches of 48 arithmetic examples and 3,000 steps. Every tenth step used a batch of eight array examples. The first lowest validation loss occurred at step 1,500, which supplied the saved weights.

[Training data](../r1data.py) covers operands `A B C 1 2 3`, one binary operation or two with explicit parentheses. Inner operations include floor division. Outer operations are addition, subtraction and multiplication. Single-operation prompts also have English forms such as `subtract B from A`. Whitespace in symbolic input is ignored. Longer expressions and free-form descriptions are outside the experiment.

The split hashes the complete target program, keeping English and symbolic variants together. The model saw 4,317 arithmetic prompts in training and 571 in validation. Greedy decoding reproduced **584/584 held-out prompts** (564 distinct target programs). Tests also compare execution against Python arithmetic on three input triples per prompt. The held-out programs use the same expression shapes as training.

The four array prompts and their programs were **in training**. Tests execute generated programs on 32 arrays with lengths 0 through 31, including negative values and duplicates. This checks whether the generated algorithms run on new inputs. It does not establish that the model can invent an unseen algorithm or outperform Python generation.

Both fine-tuning scripts default to the current `r1gpt_v2.pt`. The local starting weights for this experiment had already received additional training and differ from the original GitHub v2 weights. The programming checkpoint records the starting SHA-256, instruction vocabulary and training settings. Retraining from the repository's original v2 weights can produce different results.
