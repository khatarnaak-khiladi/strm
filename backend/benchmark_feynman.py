"""
benchmark_feynman.py
====================
Contribution: Feynman Symbolic Regression Benchmark for NSSR
Author: Contribution for vardhin/strm

WHAT THIS DOES
--------------
Runs NSSR against a curated subset of the Feynman Symbolic Regression Benchmark
(Udrescu & Tegmark 2020).  Each equation is tested by:
  1. Generating N random example pairs (inputs → output)
  2. Submitting to the NSSR server via its HTTP API
  3. Comparing the discovered R² against a passing threshold

The final report shows:
  - Per-equation: success/fail, discovered expression, R², time
  - Overall: discovery rate (%), mean R², pass/fail table

SETUP
-----
  1. pip install requests tqdm
  2. Start the NSSR backend server  (python backend/server.py)
  3. python benchmark_feynman.py

You can also run a quick smoke-test on just the first 5 equations:
  python benchmark_feynman.py --quick

EXTENDING
---------
Add more equations by appending to FEYNMAN_EQUATIONS below.
Each entry is a dict:
    name        : human-readable label
    variables   : list of (symbol, min, max) for each input
    fn          : Python lambda computing the expected output
    n_examples  : number of training examples to generate
    description : the LaTeX/math form
"""

import argparse
import math
import random
import time
import json
from typing import Callable

# Optional imports — graceful degradation if not installed
try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False
    print("[benchmark] 'requests' not installed. Run: pip install requests")

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SERVER_URL   = "http://localhost:8000"   # adjust if server runs on a diff port
R2_THRESHOLD = 0.999                     # R² must exceed this to count as "solved"
RANDOM_SEED  = 42


# ---------------------------------------------------------------------------
# Feynman equation definitions
# Variables: list of (symbol, lo, hi) — uniform random in [lo, hi]
# fn: lambda(*args) -> float
# ---------------------------------------------------------------------------

FEYNMAN_EQUATIONS = [
    # ── Mechanics ────────────────────────────────────────────────────────
    {
        "name": "Kinetic Energy",
        "description": "KE = 0.5 * m * v²",
        "variables": [("m", 1.0, 5.0), ("v", 1.0, 10.0)],
        "fn": lambda m, v: 0.5 * m * v * v,
        "n_examples": 50,
    },
    {
        "name": "Potential Energy",
        "description": "PE = m * g * h",
        "variables": [("m", 1.0, 5.0), ("h", 1.0, 20.0)],
        "fn": lambda m, h: m * 9.8 * h,
        "n_examples": 50,
    },
    {
        "name": "Gravitational Force",
        "description": "F = G*m1*m2 / r²",
        "variables": [("m1", 1.0, 5.0), ("m2", 1.0, 5.0), ("r", 1.0, 10.0)],
        "fn": lambda m1, m2, r: 6.674e-11 * m1 * m2 / (r * r),
        "n_examples": 60,
    },
    {
        "name": "Momentum",
        "description": "p = m * v",
        "variables": [("m", 1.0, 5.0), ("v", 0.5, 20.0)],
        "fn": lambda m, v: m * v,
        "n_examples": 40,
    },
    {
        "name": "Power",
        "description": "P = F * v",
        "variables": [("F", 1.0, 50.0), ("v", 0.1, 20.0)],
        "fn": lambda F, v: F * v,
        "n_examples": 40,
    },
    {
        "name": "Centripetal Acceleration",
        "description": "a = v² / r",
        "variables": [("v", 1.0, 20.0), ("r", 0.5, 10.0)],
        "fn": lambda v, r: v * v / r,
        "n_examples": 50,
    },
    {
        "name": "Work",
        "description": "W = F * d * cos(θ)",
        "variables": [("F", 1.0, 100.0), ("d", 0.1, 50.0), ("theta", 0.0, math.pi/2)],
        "fn": lambda F, d, theta: F * d * math.cos(theta),
        "n_examples": 60,
    },
    # ── Waves & Oscillations ─────────────────────────────────────────────
    {
        "name": "Spring Potential Energy",
        "description": "E = 0.5 * k * x²",
        "variables": [("k", 1.0, 10.0), ("x", 0.0, 5.0)],
        "fn": lambda k, x: 0.5 * k * x * x,
        "n_examples": 50,
    },
    {
        "name": "Simple Pendulum Period",
        "description": "T = 2π√(L/g)",
        "variables": [("L", 0.1, 5.0)],
        "fn": lambda L: 2 * math.pi * math.sqrt(L / 9.8),
        "n_examples": 40,
    },
    {
        "name": "Wave Speed",
        "description": "v = f * λ",
        "variables": [("f", 1.0, 1000.0), ("lam", 0.001, 10.0)],
        "fn": lambda f, lam: f * lam,
        "n_examples": 40,
    },
    # ── Electricity ──────────────────────────────────────────────────────
    {
        "name": "Ohm's Law",
        "description": "V = I * R",
        "variables": [("I", 0.001, 10.0), ("R", 1.0, 1000.0)],
        "fn": lambda I, R: I * R,
        "n_examples": 40,
    },
    {
        "name": "Electrical Power",
        "description": "P = I² * R",
        "variables": [("I", 0.01, 10.0), ("R", 1.0, 500.0)],
        "fn": lambda I, R: I * I * R,
        "n_examples": 50,
    },
    {
        "name": "Capacitor Energy",
        "description": "E = 0.5 * C * V²",
        "variables": [("C", 1e-6, 1e-3), ("V", 1.0, 100.0)],
        "fn": lambda C, V: 0.5 * C * V * V,
        "n_examples": 50,
    },
    {
        "name": "Coulomb Force",
        "description": "F = k * q1 * q2 / r²",
        "variables": [("q1", 1e-9, 1e-6), ("q2", 1e-9, 1e-6), ("r", 0.01, 1.0)],
        "fn": lambda q1, q2, r: 8.99e9 * q1 * q2 / (r * r),
        "n_examples": 60,
    },
    # ── Thermodynamics ───────────────────────────────────────────────────
    {
        "name": "Ideal Gas Law (pressure)",
        "description": "P = nRT / V",
        "variables": [("n", 0.1, 5.0), ("T", 200.0, 500.0), ("V", 0.001, 0.1)],
        "fn": lambda n, T, V: n * 8.314 * T / V,
        "n_examples": 60,
    },
    {
        "name": "Heat Conduction",
        "description": "Q = k * A * ΔT / d",
        "variables": [("k", 0.1, 400.0), ("A", 0.01, 10.0),
                      ("dT", 1.0, 100.0), ("d", 0.001, 1.0)],
        "fn": lambda k, A, dT, d: k * A * dT / d,
        "n_examples": 60,
    },
    # ── Geometry ─────────────────────────────────────────────────────────
    {
        "name": "Circle Area",
        "description": "A = π * r²",
        "variables": [("r", 0.1, 20.0)],
        "fn": lambda r: math.pi * r * r,
        "n_examples": 40,
    },
    {
        "name": "Sphere Volume",
        "description": "V = (4/3) * π * r³",
        "variables": [("r", 0.1, 10.0)],
        "fn": lambda r: (4/3) * math.pi * r ** 3,
        "n_examples": 40,
    },
    {
        "name": "Hypotenuse",
        "description": "c = √(a² + b²)",
        "variables": [("a", 1.0, 20.0), ("b", 1.0, 20.0)],
        "fn": lambda a, b: math.sqrt(a * a + b * b),
        "n_examples": 50,
    },
    # ── Optics / Relativity ──────────────────────────────────────────────
    {
        "name": "Snell's Law (refracted angle)",
        "description": "sin(θ₂) = n₁/n₂ * sin(θ₁)",
        "variables": [("n1", 1.0, 2.5), ("n2", 1.0, 2.5), ("theta1", 0.0, 1.0)],
        "fn": lambda n1, n2, theta1: (n1 / n2) * math.sin(theta1),
        "n_examples": 60,
    },
    {
        "name": "Relativistic Energy",
        "description": "E = mc²",
        "variables": [("m", 0.001, 10.0)],
        "fn": lambda m: m * (3e8) ** 2,
        "n_examples": 40,
    },
]


# ---------------------------------------------------------------------------
# Example generation
# ---------------------------------------------------------------------------

def generate_examples(
    variables: list,
    fn: Callable,
    n: int,
    seed: int = RANDOM_SEED,
) -> list[dict]:
    """Generate N input/output example dicts for one equation."""
    rng = random.Random(seed)
    examples = []
    for _ in range(n):
        vals = [rng.uniform(lo, hi) for _, lo, hi in variables]
        try:
            out = fn(*vals)
            if not math.isfinite(out):
                continue
        except Exception:
            continue
        examples.append({"inputs": vals, "output": out})
    return examples


# ---------------------------------------------------------------------------
# API helpers (mirrors experiment_noise.py style)
# ---------------------------------------------------------------------------

def _api(method: str, path: str, payload: dict = None) -> dict | None:
    if not HAS_REQUESTS:
        return None
    url = SERVER_URL + path
    try:
        if method.upper() == "POST":
            resp = requests.post(url, json=payload, timeout=300)
        else:
            resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        print(f"[benchmark] ✗ Cannot connect to {SERVER_URL}. Is the server running?")
        return None
    except Exception as e:
        print(f"[benchmark] ✗ API error on {path}: {e}")
        return None


def _create_dataset(name: str, examples: list[dict]) -> bool:
    result = _api("POST", "/datasets", {
        "name": name,
        "examples": examples,
    })
    return result is not None


def _train(target_name: str, dataset_name: str,
           max_depth: int = 4, num_epochs: int = 50,
           max_search_steps: int = 20) -> dict | None:
    return _api("POST", "/train", {
        "name": target_name,
        "dataset": dataset_name,
        "max_depth": max_depth,
        "num_epochs": num_epochs,
        "max_search_steps": max_search_steps,
    })


# ---------------------------------------------------------------------------
# Single-equation benchmark
# ---------------------------------------------------------------------------

def run_one(eq: dict, verbose: bool = True) -> dict:
    """Run NSSR on one Feynman equation. Returns result dict."""
    name = eq["name"]
    slug = name.lower().replace(" ", "_").replace("/", "_")
    dataset_name = f"feynman_{slug}"

    if verbose:
        print(f"\n{'─'*60}")
        print(f"  {name}")
        print(f"  Formula : {eq['description']}")
        print(f"  Inputs  : {[v[0] for v in eq['variables']]}")
        print(f"{'─'*60}")

    # 1. Generate examples
    examples = generate_examples(eq["variables"], eq["fn"], eq["n_examples"])
    if verbose:
        print(f"  Generated {len(examples)} examples")

    # 2. Upload dataset
    if not _create_dataset(dataset_name, examples):
        return {"name": name, "status": "error", "reason": "dataset upload failed"}

    # 3. Train
    t0 = time.time()
    result = _train(name, dataset_name)
    elapsed = time.time() - t0

    if result is None:
        return {"name": name, "status": "error", "reason": "train API failed",
                "elapsed": elapsed}

    r2      = result.get("r2", -1.0)
    success = r2 >= R2_THRESHOLD
    expr    = result.get("expression", "?")

    if verbose:
        tag = "✓ SOLVED" if success else "✗ failed"
        print(f"  [{tag}]  R² = {r2:.6f}   ({elapsed:.1f}s)")
        print(f"  Expression: {expr}")

    return {
        "name":       name,
        "description": eq["description"],
        "status":     "solved" if success else "failed",
        "r2":         r2,
        "expression": expr,
        "elapsed":    elapsed,
    }


# ---------------------------------------------------------------------------
# Dry-run mode (no server) — validates example generation only
# ---------------------------------------------------------------------------

def dry_run(equations: list[dict]) -> None:
    print("\n[DRY RUN] Validating example generation (no server needed)\n")
    all_ok = True
    for eq in equations:
        examples = generate_examples(eq["variables"], eq["fn"], eq["n_examples"])
        n = len(examples)
        # Spot-check first example
        first = examples[0]
        recomputed = eq["fn"](*first["inputs"])
        ok = abs(recomputed - first["output"]) < 1e-9
        status = "✓" if (ok and n >= 10) else "✗"
        if not ok:
            all_ok = False
        print(f"  {status}  {eq['name']:35s}  {n:3d} examples  "
              f"first_output={first['output']:.4g}")
    print(f"\nAll equations OK: {all_ok}")


# ---------------------------------------------------------------------------
# Full benchmark run
# ---------------------------------------------------------------------------

def run_benchmark(equations: list[dict], verbose: bool = True) -> None:
    print("=" * 60)
    print("  NSSR × Feynman Symbolic Regression Benchmark")
    print(f"  Server : {SERVER_URL}")
    print(f"  R² pass threshold : {R2_THRESHOLD}")
    print(f"  Equations : {len(equations)}")
    print("=" * 60)

    results = []
    iterator = tqdm(equations, desc="Equations") if HAS_TQDM else equations

    for eq in iterator:
        res = run_one(eq, verbose=verbose)
        results.append(res)

    # ── Summary ──────────────────────────────────────────────────────────
    solved  = [r for r in results if r["status"] == "solved"]
    failed  = [r for r in results if r["status"] == "failed"]
    errored = [r for r in results if r["status"] == "error"]

    r2_vals  = [r["r2"] for r in results if "r2" in r and r["r2"] > -1]
    mean_r2  = sum(r2_vals) / len(r2_vals) if r2_vals else 0.0
    rate     = len(solved) / len(results) * 100 if results else 0

    print("\n" + "=" * 60)
    print("  BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"  Total     : {len(results)}")
    print(f"  Solved    : {len(solved)}  ({rate:.1f}%)")
    print(f"  Failed    : {len(failed)}")
    print(f"  Errors    : {len(errored)}")
    print(f"  Mean R²   : {mean_r2:.6f}")
    print()

    # Per-equation table
    col = 35
    print(f"  {'Equation':{col}}  {'Status':8}  {'R²':10}  {'Time':7}  Expression")
    print(f"  {'-'*col}  {'-'*8}  {'-'*10}  {'-'*7}  ----------")
    for r in results:
        status = r["status"]
        r2_str = f"{r.get('r2', float('nan')):.6f}" if "r2" in r else "  n/a   "
        t_str  = f"{r.get('elapsed', 0):.1f}s" if "elapsed" in r else "  n/a"
        expr   = r.get("expression", r.get("reason", ""))[:40]
        icon   = "✓" if status == "solved" else ("✗" if status == "failed" else "!")
        print(f"  {icon} {r['name']:{col-2}}  {status:8}  {r2_str:10}  {t_str:7}  {expr}")

    print("=" * 60)

    # Save JSON results
    out_path = "benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump({
            "server": SERVER_URL,
            "threshold": R2_THRESHOLD,
            "n_equations": len(results),
            "n_solved": len(solved),
            "discovery_rate_pct": round(rate, 2),
            "mean_r2": round(mean_r2, 6),
            "results": results,
        }, f, indent=2)
    print(f"\n  Full results saved → {out_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Feynman Benchmark for NSSR (vardhin/strm)"
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Run only the first 5 equations (fast smoke-test)"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate example generation without hitting the server"
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress per-equation output (show only final summary)"
    )
    parser.add_argument(
        "--server", default=SERVER_URL,
        help=f"Server base URL (default: {SERVER_URL})"
    )
    args = parser.parse_args()

    SERVER_URL = args.server
    equations  = FEYNMAN_EQUATIONS[:5] if args.quick else FEYNMAN_EQUATIONS

    if args.dry_run:
        dry_run(equations)
    else:
        run_benchmark(equations, verbose=not args.quiet)
