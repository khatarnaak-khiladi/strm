r"""
render.py
=========
Contribution: Human-Readable & LaTeX Expression Renderer for NSSR
Author: Contribution for vardhin/strm

WHAT THIS DOES
--------------
Converts NSSR's internal composition trees (stored in the registry as
nested dicts like {"op": "ADD", "args": [{"op": "MUL", ...}, ...]})
into three output formats:

  1. Infix string  →  "((a * b) + (c + 1))"
  2. Pretty string →  "a·b + (c + 1)"
  3. LaTeX         →  "a \cdot b + (c + 1)"

USAGE
-----
    from render import render

    expr = {
        "op": "ADD",
        "args": [
            {"op": "MUL", "args": [{"var": "m"}, {"op": "SQ", "args": [{"var": "v"}]}]},
            {"const": 0.5}
        ]
    }

    print(render(expr, fmt="pretty"))   # 0.5 + m·v²
    print(render(expr, fmt="latex"))    # 0.5 + m \cdot v^{2}
    print(render(expr, fmt="infix"))    # (0.5 + (m * (v ^ 2)))

HOW TO INTEGRATE
----------------
In backend/executor.py or wherever NSSR returns results, import and call:

    from render import render, render_all
    human = render(result["expression_tree"])
    latex = render(result["expression_tree"], fmt="latex")

The Svelte frontend can then display `latex` using KaTeX or MathJax.

EXPRESSION TREE FORMAT
----------------------
Nodes are plain Python dicts:

    {"op": "ADD", "args": [left, right]}   ← binary operator
    {"op": "SIN", "args": [arg]}           ← unary operator
    {"var": "x"}                           ← input variable (leaf)
    {"const": 3.14}                        ← numeric constant (leaf)
    {"rule": "my_rule", "args": [...]}     ← stored registry rule (treated as fn call)

If your registry stores trees differently, adjust _parse() below.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Union
import math


# ---------------------------------------------------------------------------
# Precedence table (higher = tighter binding, like standard math)
# ---------------------------------------------------------------------------

PRECEDENCE = {
    "ADD":   10, "SUB":   10,
    "MUL":   20, "DIV":   20, "MOD":   20,
    "POW":   30, "SQ":    30, "CUBE":  30,
    "NEG":   40,
    "UNARY": 50,   # placeholder for unary fns (sin, cos, ...)
}


# ---------------------------------------------------------------------------
# Render tables per format
# ---------------------------------------------------------------------------

# (arity, infix_symbol_or_None, pretty_symbol, latex_symbol)
# None for infix_symbol means "render as function call"
OP_TABLE = {
    # Binary arithmetic
    "ADD":   (2, "+",    "+",          "+"),
    "SUB":   (2, "-",    "-",          "-"),
    "MUL":   (2, "*",    "·",          r"\cdot"),
    "DIV":   (2, "/",    "÷",          r"\frac"),   # special-cased in latex
    "MOD":   (2, "%",    " mod ",      r"\bmod"),
    "POW":   (2, "^",    "^",          "^"),         # special-cased
    "ATAN2": (2, None,   "atan2",      r"\mathrm{atan2}"),
    "HYPOT": (2, None,   "hypot",      r"\mathrm{hypot}"),
    "MIN2":  (2, None,   "min",        r"\min"),
    "MAX2":  (2, None,   "max",        r"\max"),

    # Unary — shorthand
    "NEG":   (1, None,   "-",          "-"),
    "SQ":    (1, None,   None,         None),        # renders as x²
    "CUBE":  (1, None,   None,         None),        # renders as x³
    "SQRT":  (1, None,   "√",          r"\sqrt"),    # special-cased
    "ABS":   (1, None,   "|·|",        r"\left|"),   # special-cased
    "INV":   (1, None,   "1/",         r"\frac{1}"),
    "SIGN":  (1, None,   "sign",       r"\mathrm{sign}"),
    "FLOOR": (1, None,   "⌊·⌋",       r"\lfloor"),  # special-cased
    "CEIL":  (1, None,   "⌈·⌉",       r"\lceil"),   # special-cased
    "ROUND": (1, None,   "round",      r"\mathrm{round}"),
    "EXP":   (1, None,   "e^",         "e^"),         # special-cased
    "LOG":   (1, None,   "ln",         r"\ln"),
    "LOG2":  (1, None,   "log₂",      r"\log_2"),
    "LOG10": (1, None,   "log₁₀",     r"\log_{10}"),
    "SIN":   (1, None,   "sin",        r"\sin"),
    "COS":   (1, None,   "cos",        r"\cos"),
    "TAN":   (1, None,   "tan",        r"\tan"),
    "ASIN":  (1, None,   "arcsin",     r"\arcsin"),
    "ACOS":  (1, None,   "arccos",     r"\arccos"),
    "ATAN":  (1, None,   "arctan",     r"\arctan"),
    "SINH":  (1, None,   "sinh",       r"\sinh"),
    "COSH":  (1, None,   "cosh",       r"\cosh"),
    "TANH":  (1, None,   "tanh",       r"\tanh"),

    # Legacy NSSR primitives
    "INC":   (1, None,   "+1",         "+1"),         # special-cased
    "DEC":   (1, None,   "-1",         "-1"),
    "ACCUM": (2, None,   "accum",      r"\mathrm{accum}"),
}

# Superscript unicode digits for pretty format
_SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def _sup(n: int) -> str:
    return str(n).translate(_SUPERSCRIPT)


# ---------------------------------------------------------------------------
# Core render function
# ---------------------------------------------------------------------------

def render(node: dict, fmt: str = "pretty", _prec: int = 0) -> str:
    """
    Render an NSSR expression tree node to a string.

    Parameters
    ----------
    node : dict
        Expression tree node (see module docstring for format).
    fmt  : str
        One of "pretty" (default), "latex", "infix".
    _prec : int
        Internal — caller's operator precedence (for bracket insertion).

    Returns
    -------
    str
    """
    if fmt not in ("pretty", "latex", "infix"):
        raise ValueError(f"fmt must be 'pretty', 'latex', or 'infix', got '{fmt}'")

    # ── Leaf nodes ────────────────────────────────────────────────────────
    if "var" in node:
        return _render_var(node["var"], fmt)

    if "const" in node:
        return _render_const(node["const"], fmt)

    # ── Operator node ─────────────────────────────────────────────────────
    op   = node.get("op", "").upper()
    args = node.get("args", [])

    if op not in OP_TABLE and "rule" not in node:
        return f"?{op}?"

    # Registry-stored rule: render as rule_name(arg1, arg2, ...)
    if "rule" in node:
        rname = node["rule"]
        rargs = ", ".join(render(a, fmt) for a in args)
        if fmt == "latex":
            return rf"\mathrm{{{rname}}}({rargs})"
        return f"{rname}({rargs})"

    arity, *_ = OP_TABLE[op]

    # ── Special cases ─────────────────────────────────────────────────────

    if op == "SQ":
        inner = render(args[0], fmt, PRECEDENCE["POW"])
        if fmt == "latex":
            return f"{inner}^{{2}}"
        if fmt == "pretty":
            return f"{inner}{_sup(2)}"
        return f"({inner} ^ 2)"

    if op == "CUBE":
        inner = render(args[0], fmt, PRECEDENCE["POW"])
        if fmt == "latex":
            return f"{inner}^{{3}}"
        if fmt == "pretty":
            return f"{inner}{_sup(3)}"
        return f"({inner} ^ 3)"

    if op == "SQRT":
        inner = render(args[0], fmt)
        if fmt == "latex":
            return rf"\sqrt{{{inner}}}"
        if fmt == "pretty":
            return f"√({inner})"
        return f"sqrt({inner})"

    if op == "ABS":
        inner = render(args[0], fmt)
        if fmt == "latex":
            return rf"\left|{inner}\right|"
        if fmt == "pretty":
            return f"|{inner}|"
        return f"abs({inner})"

    if op == "INV":
        inner = render(args[0], fmt)
        if fmt == "latex":
            return rf"\frac{{1}}{{{inner}}}"
        if fmt == "pretty":
            return f"1/{inner}"
        return f"(1 / {inner})"

    if op == "EXP":
        inner = render(args[0], fmt)
        if fmt == "latex":
            return rf"e^{{{inner}}}"
        if fmt == "pretty":
            return f"e^({inner})"
        return f"exp({inner})"

    if op == "DIV" and fmt == "latex":
        num = render(args[0], fmt)
        den = render(args[1], fmt)
        return rf"\frac{{{num}}}{{{den}}}"

    if op == "POW":
        base = render(args[0], fmt, PRECEDENCE["POW"])
        exp  = render(args[1], fmt, PRECEDENCE["UNARY"])
        if fmt == "latex":
            return f"{base}^{{{exp}}}"
        if fmt == "pretty":
            # Try unicode superscript for small integers
            try:
                ei = int(args[1].get("const", "x"))
                if 0 <= ei <= 9:
                    return f"{base}{_sup(ei)}"
            except (TypeError, AttributeError, ValueError):
                pass
            return f"{base}^{exp}"
        return f"({base} ^ {exp})"

    if op == "FLOOR":
        inner = render(args[0], fmt)
        if fmt == "latex":
            return rf"\lfloor {inner} \rfloor"
        if fmt == "pretty":
            return f"⌊{inner}⌋"
        return f"floor({inner})"

    if op == "CEIL":
        inner = render(args[0], fmt)
        if fmt == "latex":
            return rf"\lceil {inner} \rceil"
        if fmt == "pretty":
            return f"⌈{inner}⌉"
        return f"ceil({inner})"

    if op == "NEG":
        inner = render(args[0], fmt, PRECEDENCE["NEG"])
        if fmt == "latex":
            return f"-{inner}"
        return f"-{inner}"

    if op == "INC":
        inner = render(args[0], fmt)
        if fmt == "latex":
            return f"({inner} + 1)"
        return f"({inner} + 1)"

    if op == "DEC":
        inner = render(args[0], fmt)
        if fmt == "latex":
            return f"({inner} - 1)"
        return f"({inner} - 1)"

    # ── Generic binary infix ──────────────────────────────────────────────
    _, infix_sym, pretty_sym, latex_sym = OP_TABLE[op]
    my_prec = PRECEDENCE.get(op, 5)

    # Associative ops (ADD, MUL): right child at same precedence needs no parens
    # Non-associative ops (SUB, DIV): right child at same precedence does need parens
    _ASSOC = {"ADD", "MUL"}
    right_prec = my_prec if op in _ASSOC else my_prec + 1

    if arity == 2 and infix_sym is not None:
        left  = render(args[0], fmt, my_prec)
        right = render(args[1], fmt, right_prec)
        if fmt == "latex":
            sym = latex_sym
        elif fmt == "pretty":
            sym = pretty_sym
        else:
            sym = infix_sym

        expr = f"{left} {sym} {right}"
        if my_prec < _prec:
            if fmt == "latex":
                return rf"\left({expr}\right)"
            return f"({expr})"
        return expr

    # ── Generic function call ─────────────────────────────────────────────
    rendered_args = ", ".join(render(a, fmt) for a in args)
    if fmt == "latex":
        fname = latex_sym or rf"\mathrm{{{op.lower()}}}"
        return f"{fname}({rendered_args})"
    fname = pretty_sym or op.lower()
    return f"{fname}({rendered_args})"


# ---------------------------------------------------------------------------
# Leaf helpers
# ---------------------------------------------------------------------------

def _render_var(name: str, fmt: str) -> str:
    if fmt == "latex":
        # Single-letter vars get italicised automatically in math mode
        if len(name) == 1:
            return name
        return rf"\mathrm{{{name}}}"
    return name


def _render_const(val: float, fmt: str) -> str:
    # Detect common constants and multiples of π
    if abs(val - math.pi) < 1e-9:
        return r"\pi" if fmt == "latex" else "π"
    if abs(val - 2 * math.pi) < 1e-9:
        return r"2\pi" if fmt == "latex" else "2π"
    if abs(val - 0.5 * math.pi) < 1e-9:
        return r"\frac{\pi}{2}" if fmt == "latex" else "π/2"
    if abs(val - math.e) < 1e-9:
        return "e"
    if abs(val - 0.5) < 1e-9:
        return r"\frac{1}{2}" if fmt == "latex" else "½"
    if abs(val - 1/3) < 1e-9:
        return r"\frac{1}{3}" if fmt == "latex" else "⅓"
    if abs(val - 4/3) < 1e-9:
        return r"\frac{4}{3}" if fmt == "latex" else "4/3"
    # Format: drop trailing zeros, keep up to 6 sig figs
    if val == int(val) and abs(val) < 1e6:
        return str(int(val))
    return f"{val:.6g}"


# ---------------------------------------------------------------------------
# Convenience helpers
# ---------------------------------------------------------------------------

def render_all(node: dict) -> dict[str, str]:
    """Return all three formats at once."""
    return {
        "infix":  render(node, fmt="infix"),
        "pretty": render(node, fmt="pretty"),
        "latex":  render(node, fmt="latex"),
    }


def wrap_latex(expr_latex: str, display: bool = False) -> str:
    """
    Wrap a rendered LaTeX expression for use in a web page.
    display=True → block math ($$...$$), False → inline ($...$).
    """
    delim = "$$" if display else "$"
    return f"{delim}{expr_latex}{delim}"


# ---------------------------------------------------------------------------
# Smoke tests
# ---------------------------------------------------------------------------

_TESTS = [
    # (description, tree, expected_pretty, expected_latex)
    (
        "KE = 0.5 * m * v²",
        {"op": "MUL", "args": [
            {"const": 0.5},
            {"op": "MUL", "args": [
                {"var": "m"},
                {"op": "SQ", "args": [{"var": "v"}]}
            ]}
        ]},
        "½ · m · v²",
        r"\frac{1}{2} \cdot m \cdot v^{2}",
    ),
    (
        "Gravitational potential: -G*m/r",
        {"op": "NEG", "args": [
            {"op": "DIV", "args": [
                {"op": "MUL", "args": [{"var": "G"}, {"var": "m"}]},
                {"var": "r"}
            ]}
        ]},
        "-(G · m ÷ r)",
        r"-\frac{G \cdot m}{r}",
    ),
    (
        "Sine wave: A * sin(ω*t)",
        {"op": "MUL", "args": [
            {"var": "A"},
            {"op": "SIN", "args": [
                {"op": "MUL", "args": [{"var": "ω"}, {"var": "t"}]}
            ]}
        ]},
        "A · sin(ω · t)",
        r"A \cdot \sin(ω \cdot t)",
    ),
    (
        "Simple pendulum period: 2π * sqrt(L/g)",
        {"op": "MUL", "args": [
            {"const": 2 * math.pi},
            {"op": "SQRT", "args": [
                {"op": "DIV", "args": [{"var": "L"}, {"var": "g"}]}
            ]}
        ]},
        "2π · √(L ÷ g)",
        r"2\pi \cdot \sqrt{\frac{L}{g}}",
    ),
    (
        "Quadratic discriminant: sqrt(b²-4ac)",
        {"op": "SQRT", "args": [
            {"op": "SUB", "args": [
                {"op": "SQ", "args": [{"var": "b"}]},
                {"op": "MUL", "args": [
                    {"const": 4},
                    {"op": "MUL", "args": [{"var": "a"}, {"var": "c"}]}
                ]}
            ]}
        ]},
        "√(b² - 4 · a · c)",
        r"\sqrt{b^{2} - 4 \cdot a \cdot c}",
    ),
    (
        "Floor and ceil",
        {"op": "ADD", "args": [
            {"op": "FLOOR", "args": [{"var": "x"}]},
            {"op": "CEIL",  "args": [{"var": "y"}]}
        ]},
        "⌊x⌋ + ⌈y⌉",
        r"\lfloor x \rfloor + \lceil y \rceil",
    ),
    (
        "INC/DEC (legacy NSSR ops)",
        {"op": "ADD", "args": [
            {"op": "INC", "args": [{"var": "n"}]},
            {"op": "DEC", "args": [{"var": "m"}]}
        ]},
        "(n + 1) + (m - 1)",
        r"(n + 1) + (m - 1)",
    ),
]


def _run_tests() -> None:
    print("render.py — smoke tests\n")
    passed = 0
    for desc, tree, exp_pretty, exp_latex in _TESTS:
        pretty = render(tree, fmt="pretty")
        latex  = render(tree, fmt="latex")
        infix  = render(tree, fmt="infix")

        ok_pretty = (pretty == exp_pretty)
        ok_latex  = (latex  == exp_latex)

        status = "✓" if (ok_pretty and ok_latex) else "✗"
        print(f"  {status} {desc}")
        if not ok_pretty:
            print(f"      pretty  got : {pretty!r}")
            print(f"      pretty  exp : {exp_pretty!r}")
        if not ok_latex:
            print(f"      latex   got : {latex!r}")
            print(f"      latex   exp : {exp_latex!r}")
        print(f"      infix   : {infix}")
        print(f"      pretty  : {pretty}")
        print(f"      latex   : {latex}")
        print()

        if ok_pretty and ok_latex:
            passed += 1

    print(f"{passed}/{len(_TESTS)} tests passed.")

    # Show render_all() output
    print("\nrender_all() demo:")
    demo = {"op": "ADD", "args": [
        {"op": "MUL", "args": [{"var": "m"}, {"var": "c"}]},
        {"op": "SQ",  "args": [{"const": math.e}]}
    ]}
    for k, v in render_all(demo).items():
        print(f"  {k:8s}: {v}")


if __name__ == "__main__":
    _run_tests()
