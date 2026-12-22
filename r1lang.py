"""R1Lang v1. Each symbol has one dedicated ID after the v2 BPE vocabulary."""

from dataclasses import dataclass


BASE = 783
SYMBOLS = (
    "CODE RET SET IF ELSE WHILE END PUT "
    "ADD SUB MUL DIV EQ LT LE LEN GET "
    "A B C X I J K T -1 0 1 2 3"
).split()
IDS = {symbol: BASE + index for index, symbol in enumerate(SYMBOLS)}
VOCAB_SIZE = BASE + len(SYMBOLS)


def encode(source):
    try:
        return [IDS[word] for word in source.split()]
    except KeyError as error:
        raise ValueError(f"Unknown R1Lang instruction {error.args[0]!r}") from None


def decode(tokens):
    if any(type(token) is not int or not BASE <= token < VOCAB_SIZE for token in tokens):
        raise ValueError("Invalid R1Lang token")
    return " ".join(SYMBOLS[token - BASE] for token in tokens)


REGISTERS = ("I", "J", "K", "T")
ARITHMETIC = ("ADD", "SUB", "MUL", "DIV")
COMPARISONS = ("EQ", "LT", "LE")
INTEGERS = ARITHMETIC + ("LEN", "GET", "A", "B", "C", "-1", "0", "1", "2", "3") + REGISTERS
STATEMENTS = ("RET", "SET", "IF", "WHILE", "PUT")
MAX_TOKENS = 128
MAX_ARRAY = 1024


@dataclass(frozen=True)
class Node:
    op: str
    args: tuple = ()


class Incomplete(ValueError):
    def __init__(self, choices):
        self.allowed = [IDS[word] for word in choices]
        super().__init__("Expected " + " or ".join(choices))


class Parser:
    def __init__(self, tokens):
        if len(tokens) > MAX_TOKENS:
            raise ValueError("Program too long")
        self.tokens = tokens
        self.index = 0

    def take(self, choices):
        if self.index == len(self.tokens):
            raise Incomplete(choices)
        token = self.tokens[self.index]
        if type(token) is not int or not BASE <= token < VOCAB_SIZE or SYMBOLS[token - BASE] not in choices:
            raise ValueError(f"Invalid token {token!r} at position {self.index}")
        self.index += 1
        return SYMBOLS[token - BASE]

    def expression(self, choices=INTEGERS):
        op = self.take(choices)
        if op in ARITHMETIC or op in COMPARISONS:
            return Node(op, (self.expression(), self.expression()))
        if op in ("LEN", "GET"):
            self.take(("X",))
            return Node(op, () if op == "LEN" else (self.expression(),))
        return Node(op)

    def block(self, terminators=()):
        statements = []
        while True:
            op = self.take(STATEMENTS + terminators)
            if op in terminators:
                return tuple(statements), op
            if op == "RET":
                args = (self.expression(INTEGERS + ("X",)),)
            elif op == "SET":
                args = (self.take(REGISTERS), self.expression())
            elif op == "PUT":
                args = (self.expression(), self.expression())
            else:
                condition = self.expression(COMPARISONS)
                body, end = self.block(("END", "ELSE") if op == "IF" else ("END",))
                alternative = self.block(("END",))[0] if end == "ELSE" else ()
                args = (condition, body, alternative)
            statements.append(Node(op, args))
            if op == "RET" and not terminators:
                if self.index != len(self.tokens):
                    raise ValueError("Unexpected tokens after return")
                return tuple(statements), None


def parse(tokens):
    return Parser(tokens).block()[0]


def allowed_next(tokens):
    """Valid next instruction IDs for a prefix, or an empty list after RET."""
    try:
        parse(tokens)
    except Incomplete as missing:
        return missing.allowed
    return []


def integer(value):
    if type(value) is not int or not -(2**63) <= value < 2**63:
        raise ValueError("Expected a signed 64-bit integer")
    return value


class Machine:
    def __init__(self, inputs, array, limit):
        if len(array) > MAX_ARRAY:
            raise ValueError("Array too long")
        self.array = [integer(value) for value in array]
        self.values = dict.fromkeys(REGISTERS, 0)
        self.values.update(zip("ABC", map(integer, inputs)))
        self.remaining = limit

    def tick(self):
        self.remaining -= 1
        if self.remaining < 0:
            raise ValueError("Execution budget exhausted")

    def index(self, node):
        index = self.value(node)
        if not 0 <= index < len(self.array):
            raise ValueError("Array index out of bounds")
        return index

    def value(self, node):
        self.tick()
        op = node.op
        if op == "X":
            return self.array
        if op == "LEN":
            return len(self.array)
        if op == "GET":
            return self.array[self.index(node.args[0])]
        if not node.args:
            return self.values[op] if op in self.values else int(op)
        left, right = map(self.value, node.args)
        if op == "EQ":
            return left == right
        if op == "LT":
            return left < right
        if op == "LE":
            return left <= right
        if op == "ADD":
            return integer(left + right)
        if op == "SUB":
            return integer(left - right)
        if op == "MUL":
            return integer(left * right)
        if right == 0:
            raise ValueError("Division by zero")
        return integer(left // right)

    def run(self, statements):
        for node in statements:
            self.tick()
            if node.op == "RET":
                return self.value(node.args[0])
            if node.op == "SET":
                destination, expression = node.args
                self.values[destination] = self.value(expression)
            elif node.op == "PUT":
                index, expression = node.args
                self.array[self.index(index)] = self.value(expression)
            else:
                condition, body, alternative = node.args
                if node.op == "IF":
                    result = self.run(body if self.value(condition) else alternative)
                    if result is not None:
                        return result
                else:
                    while self.value(condition):
                        result = self.run(body)
                        if result is not None:
                            return result


def execute(tokens, *, a=0, b=0, c=0, x=(), limit=100_000):
    return Machine((a, b, c), x, integer(limit)).run(parse(tokens))
