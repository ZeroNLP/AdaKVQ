"""Exact, bounded math comparison. No float tolerance and no eval/parse_expr."""

from __future__ import annotations

import ast
import re
import signal

import sympy as sp
from lark.exceptions import LarkError
from sympy.parsing.latex import parse_latex
from sympy.parsing.latex.errors import LaTeXParsingError


def clean(text):
    text = str(text).strip().replace("−", "-").replace("π", r"\pi").replace("×", "*")
    text = text.strip("$").strip()
    if text.startswith(r"\(") and text.endswith(r"\)"):
        text = text[2:-2]
    for token in (r"\left", r"\right", r"\displaystyle", r"\,", r"\;", r"\!", r"\quad", r"\qquad"):
        text = text.replace(token, "")
    text = text.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    return re.sub(r"\s+", "", text)


def _ast_math(text):
    """Only arithmetic AST nodes construct SymPy objects; no executable strings."""
    denominators = []
    text = text.replace("^", "**")
    text = re.sub(r"√(\d+)", r"sqrt(\1)", text)
    text = re.sub(r"sqrt(\d+)", r"sqrt(\1)", text)
    text = re.sub(r"(?<![\w.])(\d{1,5})!!(?![!])", r"doublefactorial(\1)", text)
    text = re.sub(r"(?<=\d)(?=(?:sqrt|pi|[A-Za-z]\b))", "*", text)
    text = re.sub(r"(?<=[\d)])(?=\()", "*", text)
    tree = ast.parse(text, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 240:
        raise ValueError("Expression AST too large")

    def visit(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            token = ast.get_source_segment(text, n)
            return sp.Rational(token)
        if isinstance(n, ast.Name):
            if n.id in ("pi", "i"):
                return {"pi": sp.pi, "i": sp.I}[n.id]
            if len(n.id) != 1 or not n.id.isalpha():
                raise ValueError("Unresolved identifier")
            return sp.Symbol(n.id)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            v = visit(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp):
            a, b = visit(n.left), visit(n.right)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if isinstance(n.op, ast.Div):
                denominators.append(b)
                return a / b
            if isinstance(n.op, ast.Pow):
                if b.is_number and (abs(b) > 20000 or not b.is_finite):
                    raise ValueError("Exponent resource limit")
                if b.is_number and b < 0:
                    denominators.append(a)
                return a**b
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and not n.keywords
            and len(n.args) == 1
        ):
            arg = visit(n.args[0])
            allowed = {
                "sqrt": sp.sqrt,
                "sin": sp.sin,
                "cos": sp.cos,
                "tan": sp.tan,
                "log": sp.log,
                "exp": sp.exp,
                "abs": sp.Abs,
                "factorial": sp.factorial,
                "doublefactorial": sp.factorial2,
            }
            if n.func.id in ("factorial", "doublefactorial") and (
                not arg.is_Integer or not 0 <= arg <= 10000
            ):
                raise ValueError("Factorial resource limit")
            if n.func.id in allowed:
                return allowed[n.func.id](arg)
        raise ValueError("Unsupported arithmetic syntax")

    return visit(tree.body), denominators


def latex_arithmetic(text):
    """Translate elementary LaTeX structurally, retaining every fraction grouping."""

    def group(pos):
        if pos >= len(text):
            raise ValueError("Missing LaTeX argument")
        if text[pos] != "{":
            if text[pos].isalnum():
                return text[pos], pos + 1
            raise ValueError("Unsupported unbraced LaTeX argument")
        start, level = pos + 1, 1
        for end in range(start, len(text)):
            level += (text[end] == "{") - (text[end] == "}")
            if level == 0:
                return latex_arithmetic(text[start:end]), end + 1
        raise ValueError("Unclosed LaTeX argument")

    out, pos = [], 0
    while pos < len(text):
        if text.startswith(r"\frac", pos):
            a, pos = group(pos + 5)
            b, pos = group(pos)
            out.append(f"(({a})/({b}))")
        elif text.startswith(r"\sqrt", pos):
            pos += 5
            if pos < len(text) and text[pos] == "[":
                end = text.index("]", pos)
                degree = text[pos + 1 : end]
                if not degree.isdigit() or not 1 <= int(degree) <= 100:
                    raise ValueError("Invalid root degree")
                a, pos = group(end + 1)
                out.append(f"(({a})**(1/{degree}))")
            else:
                a, pos = group(pos)
                out.append(f"sqrt({a})")
        elif text.startswith(r"\pi", pos):
            out.append("pi")
            pos += 3
        elif text.startswith(r"\cdot", pos):
            out.append("*")
            pos += 5
        elif text.startswith(r"\times", pos):
            out.append("*")
            pos += 6
        elif text[pos] == "{":
            a, pos = group(pos)
            out.append(f"({a})")
        else:
            out.append(text[pos])
            pos += 1
    return "".join(out)


def parse_scalar(raw):
    text = clean(raw)
    if (
        not text
        or len(text) > 2400
        or any(s in text for s in ("__", "approx", "≈", "=", "<", ">", "..."))
    ):
        raise ValueError("Not an exact standalone scalar/expression")
    if re.fullmatch(r"[+-]?\d+", text):
        return sp.Integer(text), []
    plain = latex_arithmetic(text)
    if "\\" not in plain:
        value, denominators = _ast_math(plain)
    else:
        if not re.fullmatch(r"[A-Za-z0-9+*/^!(){}\[\].,\\|-]+", text):
            raise ValueError("Unsupported expression characters")
        macros = set(re.findall(r"\\([A-Za-z]+)", text))
        if not macros <= {
            "frac",
            "sqrt",
            "pi",
            "cdot",
            "times",
            "sin",
            "cos",
            "tan",
            "log",
            "ln",
            "exp",
        }:
            raise ValueError("Unknown LaTeX command or semantic constraints")
        # lark treats pi as a free symbol in some installed SymPy versions.
        subs = {}
        if r"\pi" in text:
            alias = next((s for s in "zuvwp" if s not in text.replace(r"\pi", "")), None)
            if alias is None:
                raise ValueError("No free pi alias")
            text = text.replace(r"\pi", alias)
            subs[sp.Symbol(alias)] = sp.pi
        value = parse_latex(text, backend="lark")
        if not isinstance(value, sp.Expr):
            raise ValueError("Ambiguous/non-scalar LaTeX parse")
        value = value.subs(subs)
        denominators = [p.base for p in value.atoms(sp.Pow) if p.exp.is_negative]
        # Cancellation inside a LaTeX parser could discard a domain exclusion.
        if value.free_symbols and (
            r"\frac" in text or "/" in text or "^-" in text or "^{-" in text
        ):
            raise ValueError("Unsupported symbolic quotient")
    if value.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
        raise ValueError("Non-finite/undefined scalar")
    return value, denominators


def split_top(text):
    parts, start, level = [], 0, 0
    for i, c in enumerate(text):
        if c in "({[":
            level += 1
        elif c in ")}]":
            level -= 1
        elif c == "," and level == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return parts


def parse_answer(raw):
    text = clean(raw)
    if text.startswith(r"\{") and text.endswith(r"\}"):
        text = text[1:-2] + "}"
    if text.startswith("{") and text.endswith("}") and len(split_top(text[1:-1])) > 1:
        return sp.FiniteSet(*(parse_scalar(x)[0] for x in split_top(text[1:-1])))
    if text[:1] in ("(", "[") and text[-1:] in (")", "]") and "," in text:
        return (text[0], text[-1], [parse_scalar(x) for x in split_top(text[1:-1])])
    return (None, None, [parse_scalar(text)])


def equal_scalar(a, b):
    x, xd = a
    y, yd = b
    if {sp.srepr(d) for d in xd if d.free_symbols} != {sp.srepr(d) for d in yd if d.free_symbols}:
        return None
    delta = sp.simplify(x - y)
    return True if delta == 0 else delta.is_zero


def expired(*_):
    raise TimeoutError


def equivalent(answer, reference):
    """Return None for unsupported expressions. Never execute a model string."""
    if not answer.strip() or not reference.strip():
        return None
    if clean(answer) == clean(reference):
        return True
    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(8)
    try:
        left, right = parse_answer(answer), parse_answer(reference)
        if isinstance(left, sp.FiniteSet) or isinstance(right, sp.FiniteSet):
            return left == right
        if left[:2] != right[:2] or len(left[2]) != len(right[2]):
            return False
        results = [equal_scalar(x, y) for x, y in zip(left[2], right[2])]
        if False in results:
            return False
        return None if None in results else True
    except (
        LaTeXParsingError,
        LarkError,
        ValueError,
        SyntaxError,
        ArithmeticError,
        TypeError,
        RecursionError,
        TimeoutError,
    ):
        return None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
