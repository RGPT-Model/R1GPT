import operator
import random
import unittest

import torch

import r1code
import r1lang as lang
from r1data import ALGORITHMS, examples, split


def arithmetic_reference(prompt, values):
    inputs = dict(zip("ABC123", (*values, 1, 2, 3)))
    if " " in prompt:
        verb, first, _, second = prompt.split()
        left, right = inputs[first], inputs[second]
        if verb == "subtract":
            return right - left
        return {"add": operator.add, "multiply": operator.mul, "divide": operator.floordiv}[verb](left, right)
    ops = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.floordiv}
    if "(" in prompt:
        start = prompt.index("(")
        inputs["T"] = arithmetic_reference(prompt[start + 1:start + 4], values)
        prompt = prompt[:start] + "T" + prompt[start + 5:]
    left, symbol, right = prompt
    return ops[symbol](inputs[left], inputs[right])


class LanguageTests(unittest.TestCase):
    def test_instruction_ids(self):
        tokens = lang.encode("RET MUL ADD A B C")
        self.assertEqual(tokens, [784, 793, 791, 800, 801, 802])
        self.assertEqual(lang.decode(tokens), "RET MUL ADD A B C")
        self.assertEqual(lang.execute(tokens, a=5, b=3, c=2), 16)
        self.assertEqual(lang.execute(lang.encode("RET DIV -1 2")), -1)

    def test_prefix_constraints(self):
        self.assertEqual(lang.allowed_next(lang.encode("SET")), lang.encode("I J K T"))
        self.assertEqual(lang.allowed_next(lang.encode("IF")), lang.encode("EQ LT LE"))
        self.assertEqual(lang.allowed_next(lang.encode("RET GET")), lang.encode("X"))
        self.assertNotIn(lang.IDS["X"], lang.allowed_next(lang.encode("RET ADD")))
        self.assertEqual(lang.allowed_next(lang.encode("RET 1")), [])
        for source in ALGORITHMS.values():
            tokens = lang.encode(source)
            for index, token in enumerate(tokens):
                self.assertIn(token, lang.allowed_next(tokens[:index]))
            self.assertEqual(lang.allowed_next(tokens), [])

    def test_invalid_programs(self):
        for source in ("", "RET", "RET ADD A", "RET ADD X A", "RET 0 RET 1",
                       "IF A RET 1 END RET 0", "SET A 2 RET A", "RET GET A 0",
                       "IF LT A B RET 1", "WHILE LT A B ELSE END RET 0"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                lang.parse(lang.encode(source))
        for tokens in ([0], [lang.VOCAB_SIZE], [True], [lang.IDS["RET"]] * 129):
            with self.assertRaises(ValueError):
                lang.parse(tokens)

    def test_runtime_limits(self):
        for source in ("RET DIV 1 0", "RET GET X -1", "PUT 1 2 RET X",
                       "WHILE EQ A A END RET 0", "RET ADD A 1"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                lang.execute(lang.encode(source), a=2**63 - 1, x=[0], limit=50)
        with self.assertRaises(ValueError):
            lang.execute(lang.encode("RET X"), x=[0] * (lang.MAX_ARRAY + 1))


class CheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = r1code.load_model()

    def test_arithmetic(self):
        held_out = [(prompt, target) for prompt, target in examples() if split(target) == "test"]
        expected = {target for prompt, target in held_out}
        training = {target for prompt, target in examples() if split(target) == "train"}
        self.assertTrue(expected.isdisjoint(training))
        self.assertEqual((len(held_out), len(expected)), (584, 564))
        for start in range(0, len(held_out), 64):
            batch = held_out[start:start + 64]
            predictions = r1code.generate(self.model, [prompt for prompt, target in batch])
            for (prompt, target), tokens in zip(batch, predictions, strict=True):
                with self.subTest(prompt=prompt):
                    self.assertEqual(lang.decode(tokens), target)
                    for values in ((5, 3, 2), (-7, 2, 1), (4, -3, 8)):
                        inputs = dict(zip("abc", values))
                        self.assertEqual(lang.execute(tokens, **inputs), arithmetic_reference(prompt, values))

    def test_array_programs(self):
        prompts = list(ALGORITHMS)
        programs = dict(zip(prompts, r1code.generate(self.model, prompts), strict=True))
        rng = random.Random(1234)
        for size in range(32):
            array = [rng.randint(-10, 10) for index in range(size)]
            original = array.copy()
            ordered = sorted(array)
            self.assertEqual(lang.execute(programs["sort X"], x=array), ordered)
            self.assertEqual(array, original)
            self.assertEqual(lang.execute(programs["sum X"], x=array), sum(array))
            for target in (-20, 20, 0, array[-1] if size else 1):
                found = lang.execute(programs["find A in X"], x=array, a=target)
                self.assertEqual(found, array.index(target) if target in array else -1)
                index = lang.execute(programs["binary search"], x=ordered, a=target)
                if target in ordered:
                    self.assertGreaterEqual(index, 0)
                    self.assertEqual(ordered[index], target)
                else:
                    self.assertEqual(index, -1)


if __name__ == "__main__":
    unittest.main()
