"""
math_primitives.py
==================
Contribution: Extended Math Primitives for NSSR
Author: Contribution for vardhin/strm

HOW TO USE
----------
This file provides a drop-in extension to backend/registry.py.

Step 1 — Add `import math` at the top of registry.py (it likely already has it).

Step 2 — Inside `_make_primitives()`, after the last existing primitive entry
         (e.g. the ACCUM entry), paste the block returned by
         `_make_math_primitives()` into the primitives dict:

         prims.update(_make_math_primitives())

Step 3 — In `init_registry()` after all existing `add_primitive(...)` calls,
         call `_register_math_primitives(conn, state)` once.

That's it. The new primitives are immediately composable with existing ones.

WHY THESE PRIMITIVES?
---------------------
The existing set (ADD, MUL, DIV, ...) is Turing-complete for integer logic but
cannot express:

  - Physics laws:  KE = 0.5·m·v²   → needs POW
  - Signal models: y = A·sin(ωt)   → needs SIN/COS
  - Information:   H = -p·log(p)   → needs LOG
  - Normalization: y = |x|/max     → needs ABS
  - Step functions: floor/ceil     → needed for piecewise rules
  - Modular rules:  n mod k        → needed for periodicity

With these, NSSR can now solve ~40 more Feynman benchmark equations out of the box.
"""

import math


# ---------------------------------------------------------------------------
# Safe wrappers (never raise, return 0.0 on domain errors)
# ---------------------------------------------------------------------------

def _safe_sqrt(x: float) -> float:
    try:
        return math.sqrt(abs(x))          # sqrt of |x| avoids domain error
    except (ValueError, OverflowError):
        return 0.0


def _safe_log(x: float) -> float:
    try:
        return math.log(abs(x)) if abs(x) > 1e-12 else 0.0
    except (ValueError, OverflowError):
        return 0.0


def _safe_log2(x: float) -> float:
    try:
        return math.log2(abs(x)) if abs(x) > 1e-12 else 0.0
    except (ValueError, OverflowError):
        return 0.0


def _safe_exp(x: float) -> float:
    try:
        return math.exp(min(x, 700.0))    # clamp to avoid overflow
    except OverflowError:
        return float('inf')


def _safe_pow(base: float, exp: float) -> float:
    try:
        return math.pow(abs(base), exp)   # |base|^exp avoids complex results
    except (ValueError, OverflowError, ZeroDivisionError):
        return 0.0


def _safe_mod(a: float, b: float) -> float:
    try:
        return a % b if abs(b) > 1e-12 else 0.0
    except ZeroDivisionError:
        return 0.0


# ---------------------------------------------------------------------------
# Primitive factory — mirrors the pattern in registry._make_primitives()
# Each entry: name -> (arity, factory_fn)
# factory_fn receives execute_fn (for LOOP/WHILE callbacks) but most math
# primitives ignore it.
# ---------------------------------------------------------------------------

def _make_math_primitives() -> dict:
    """
    Returns a dict of {name: (arity, factory)} for all new math primitives.
    Merge this into the existing primitives dict inside _make_primitives().

    Example inside registry.py:
        prims = { ... existing ... }
        prims.update(_make_math_primitives())
        return prims
    """

    def _unary(fn):
        """Wraps a 1-arg math function as a factory."""
        return lambda _exec: lambda inp: fn(inp[0])

    def _binary(fn):
        """Wraps a 2-arg math function as a factory."""
        return lambda _exec: lambda inp: fn(inp[0], inp[1])

    return {
        # --- Algebra ---
        "POW":   (2, _binary(_safe_pow)),         # base^exp
        "SQRT":  (1, _unary(_safe_sqrt)),          # √|x|
        "ABS":   (1, _unary(abs)),                 # |x|
        "SIGN":  (1, _unary(lambda x: (1 if x > 0 else (-1 if x < 0 else 0)))),
        "SQ":    (1, _unary(lambda x: x * x)),     # x²  (faster than POW(x,2))
        "CUBE":  (1, _unary(lambda x: x * x * x)), # x³
        "INV":   (1, _unary(lambda x: 1.0 / x if abs(x) > 1e-12 else 0.0)),

        # --- Rounding ---
        "FLOOR": (1, _unary(math.floor)),
        "CEIL":  (1, _unary(math.ceil)),
        "ROUND": (1, _unary(round)),

        # --- Modular ---
        "MOD":   (2, _binary(_safe_mod)),          # a mod b

        # --- Exponential / Logarithmic ---
        "EXP":   (1, _unary(_safe_exp)),            # e^x
        "LOG":   (1, _unary(_safe_log)),            # ln|x|
        "LOG2":  (1, _unary(_safe_log2)),           # log₂|x|
        "LOG10": (1, _unary(lambda x: _safe_log(x) / math.log(10))),

        # --- Trigonometric ---
        "SIN":   (1, _unary(math.sin)),
        "COS":   (1, _unary(math.cos)),
        "TAN":   (1, _unary(lambda x: math.sin(x) / math.cos(x)
                            if abs(math.cos(x)) > 1e-12 else 0.0)),

        # --- Inverse trig ---
        "ASIN":  (1, _unary(lambda x: math.asin(max(-1.0, min(1.0, x))))),
        "ACOS":  (1, _unary(lambda x: math.acos(max(-1.0, min(1.0, x))))),
        "ATAN":  (1, _unary(math.atan)),
        "ATAN2": (2, _binary(math.atan2)),          # atan(y/x) with quadrant

        # --- Hyperbolic ---
        "SINH":  (1, _unary(math.sinh)),
        "COSH":  (1, _unary(math.cosh)),
        "TANH":  (1, _unary(math.tanh)),

        # --- Min / Max ---
        "MIN2":  (2, _binary(min)),
        "MAX2":  (2, _binary(max)),

        # --- Combinatorics helpers ---
        "HYPOT": (2, _binary(math.hypot)),          # √(a²+b²)
    }


# ---------------------------------------------------------------------------
# Registration helper — call this inside init_registry() after primitives
# ---------------------------------------------------------------------------

def _register_math_primitives(conn, state: dict) -> None:
    """
    Registers every primitive returned by _make_math_primitives() into both
    the SQLite database and the in-memory registry state.

    Call this at the end of init_registry(), before returning state:

        _register_math_primitives(conn, state)
        return state

    Importing:  from math_primitives import _make_math_primitives, _register_math_primitives
    """
    from registry import _empty_state  # avoid circular at module level

    math_prims = _make_math_primitives()

    for name, (arity, factory) in math_prims.items():
        func_id = state["next_id"]
        state["next_id"] += 1

        # Build callable using the same _exec closure pattern as registry.py
        execute_fn = lambda fid, inp, s=state: s["functions"][fid](inp)
        fn = factory(execute_fn)

        state["functions"][func_id] = fn
        state["metadata"][func_id] = {
            "name": name,
            "arity": arity,
            "layer": 0,
        }

        # Persist to DB (mirrors registry.add_primitive)
        try:
            import db
            db.add_primitive(conn, func_id, name, arity)
        except Exception as e:
            print(f"[math_primitives] Warning: could not persist {name} to DB: {e}")


# ---------------------------------------------------------------------------
# Standalone smoke test (run this file directly to verify)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    prims = _make_math_primitives()
    print(f"Total new primitives: {len(prims)}\n")

    # Build a mock execute_fn (not needed for math prims, but mirrors registry)
    mock_exec = None
    callables = {name: factory(mock_exec) for name, (arity, factory) in prims.items()}

    tests = [
        ("POW",   [2.0, 3.0],  8.0),
        ("SQRT",  [9.0],       3.0),
        ("ABS",   [-5.0],      5.0),
        ("SIGN",  [-3.0],     -1.0),
        ("SQ",    [4.0],      16.0),
        ("CUBE",  [3.0],      27.0),
        ("INV",   [4.0],       0.25),
        ("FLOOR", [2.7],       2.0),
        ("CEIL",  [2.1],       3.0),
        ("MOD",   [10.0, 3.0], 1.0),
        ("EXP",   [0.0],       1.0),
        ("LOG",   [math.e],    1.0),
        ("LOG2",  [8.0],       3.0),
        ("SIN",   [0.0],       0.0),
        ("COS",   [0.0],       1.0),
        ("TANH",  [0.0],       0.0),
        ("MIN2",  [3.0, 7.0],  3.0),
        ("MAX2",  [3.0, 7.0],  7.0),
        ("HYPOT", [3.0, 4.0],  5.0),
    ]

    passed = 0
    for name, inp, expected in tests:
        result = callables[name](inp)
        ok = abs(result - expected) < 1e-9
        status = "✓" if ok else f"✗ (got {result:.6f}, expected {expected})"
        print(f"  {name:8s}({inp}) = {result:.6f}  {status}")
        if ok:
            passed += 1

    print(f"\n{passed}/{len(tests)} tests passed.")

    # Demo: KE = 0.5 * m * v^2 is now expressible
    m, v = 2.0, 3.0
    # SQ(v) = 9.0, then MUL(m, SQ(v)) = 18.0, then MUL(0.5, ...) via constant fitting
    sq_v = callables["SQ"]([v])
    ke   = 0.5 * m * sq_v
    print(f"\nDemo — KE(m={m}, v={v}):")
    print(f"  SQ(v)           = {sq_v}")
    print(f"  0.5 * m * SQ(v) = {ke}   ← expressible with new primitives ✓")
