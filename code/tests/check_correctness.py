"""Compare every run in results/correctness.csv with the sequential NumPy run of the same N.

    python3 tests/check_correctness.py [results/correctness.csv]

A run passes when it needs the same number of iterations and its final ||du||_2 and max
error agree with the sequential run to a relative tolerance of 1e-10 (only round-off in the
order of the global sum may differ between decompositions).
"""
import csv
import sys

RTOL = 1e-10


def close(a, b):
    return abs(a - b) <= RTOL * max(abs(a), abs(b))


def main(path):
    rows = list(csv.DictReader(open(path)))
    ref = {r["N"]: r for r in rows if r["program"] == "main_sequential.py"}
    print(f"{'N':>3}  {'program':<29} {'grid':<6} {'ranks':>5} {'iter':>5} "
          f"{'final_diff':>12} {'max_error':>12}  result")
    failed = 0
    for r in rows:
        s = ref[r["N"]]
        ok = (r["iterations"] == s["iterations"]
              and close(float(r["final_diff"]), float(s["final_diff"]))
              and close(float(r["max_error"]), float(s["max_error"])))
        failed += not ok
        print(f"{r['N']:>3}  {r['program']:<29} {r['grid']:<6} {r['ranks']:>5} {r['iterations']:>5} "
              f"{float(r['final_diff']):12.6e} {float(r['max_error']):12.6e}  {'ok' if ok else 'DIFFERENT'}")
    print(f"\n{len(rows) - failed} of {len(rows)} runs match the sequential solver")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1] if len(sys.argv) > 1 else "results/correctness.csv") else 0)
