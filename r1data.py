"""Synthetic programming tasks. Group equivalent prompt variants by target."""

import hashlib
from itertools import product

ALGORITHMS = {
    "sum X": """
        SET T 0 SET I 0
        WHILE LT I LEN X
            SET T ADD T GET X I
            SET I ADD I 1
        END
        RET T
    """,
    "find A in X": """
        SET I 0
        WHILE LT I LEN X
            IF EQ GET X I A RET I END
            SET I ADD I 1
        END
        RET -1
    """,
    "binary search": """
        SET I 0 SET J SUB LEN X 1
        WHILE LE I J
            SET K DIV ADD I J 2
            SET T GET X K
            IF EQ T A RET K END
            IF LT T A SET I ADD K 1 ELSE SET J SUB K 1 END
        END
        RET -1
    """,
    "sort X": """
        SET I 0
        WHILE LT I LEN X
            SET J ADD I 1
            WHILE LT J LEN X
                IF LT GET X J GET X I
                    SET T GET X I
                    PUT I GET X J
                    PUT J T
                END
                SET J ADD J 1
            END
            SET I ADD I 1
        END
        RET X
    """,
}

OPERATIONS = {"+": "ADD", "-": "SUB", "*": "MUL", "/": "DIV"}
VALUES = "ABC123"


def examples():
    for left, right in product(VALUES, repeat=2):
        for symbol, operation in OPERATIONS.items():
            target = f"RET {operation} {left} {right}"
            words = {
                "+": f"add {left} and {right}",
                "-": f"subtract {right} from {left}",
                "*": f"multiply {left} by {right}",
                "/": f"divide {left} by {right}",
            }
            yield f"{left}{symbol}{right}", target
            yield words[symbol], target
            for outer in "+-*":
                for third in VALUES:
                    inner = f"{operation} {left} {right}"
                    yield f"({left}{symbol}{right}){outer}{third}", f"RET {OPERATIONS[outer]} {inner} {third}"
                    yield f"{third}{outer}({left}{symbol}{right})", f"RET {OPERATIONS[outer]} {third} {inner}"


def split(target):
    bucket = int(hashlib.sha256(target.encode()).hexdigest(), 16) % 10
    return "test" if bucket == 0 else "val" if bucket == 1 else "train"
