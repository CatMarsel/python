"""Независимые проверки по строкам, амплитудам и данным доклада."""
import csv
from pathlib import Path
from fractions import Fraction
import unittest
import numpy as np
from model import Experiment, balanced_counts, radius, table, scaling
from circuit import BASES, evolve
from noise import PROFILES


class Checks(unittest.TestCase):
    def test_vectors(self):
        for n in range(2, 9):
            for k in range(1, n):
                for b in range(1, radius(n, k)+1):
                    # Схема сначала фиксирует правый край регистра.
                    expected = np.zeros(2**n)
                    for i in range(2**n):
                        bits = format(i, f"0{n}b")[::-1]
                        if bits.count("1") == k and all(
                            2*abs(n*bits[:j].count("1")-j*k) <= n*b for j in range(1,n+1)):
                            expected[i] = 1
                    for basis in BASES:
                        exp = Experiment(n,k,b,basis)
                        self.assertEqual(exp.allowed, expected.sum())
                        state = evolve(exp.circuit,n)
                        self.assertAlmostEqual(abs(expected @ state)**2/exp.allowed, 1,
                                               msg=str((n,k,b,basis)))

    def test_counts(self):
        for n in range(2, 52, 2):
            for b, c in enumerate(balanced_counts(n)[1:], 1):
                self.assertEqual(table(n,n//2,b)[0][0], c)

    def test_seed(self):
        exp = Experiment(6,3,2,"cz")
        rows = exp.measure(10000,42)
        self.assertEqual(rows, exp.measure(10000,42))
        self.assertEqual(sum(r["counts"] for r in rows),10000)

    def test_threshold(self):
        rows = scaling(32,Fraction("0.9"),"cz")[0]
        for r in rows:
            c = balanced_counts(r["n"])
            self.assertLess(10*c[r["b"]-1],9*c[-1])
            self.assertGreaterEqual(10*c[r["b"]],9*c[-1])

    def test_profiles(self):
        with Path(__file__).with_name("reference.csv").open() as stream:
            for row in csv.DictReader(stream):
                n = int(row["n"])
                if n <= 8:
                    for offset, field in enumerate(["full_pct","band_pct"]):
                        exp = Experiment(n,n//2,n//2-offset,"cz")
                        f, w = exp.noise("depol", *PROFILES[row["name"]])
                        self.assertAlmostEqual(f*100,float(row[field]),places=8)
                        self.assertLessEqual(f,w+1e-10)

    def test_phase(self):
        exp = Experiment(5,2,1,"hybrid")
        self.assertAlmostEqual(exp.noise("phase",0,0)[0],exp.f)
        self.assertAlmostEqual(exp.noise("phase",.01,.02)[1],1)


if __name__ == "__main__":
    unittest.main()
