"""Check local KL, the strict factor, the additive bound and match identity.
Uses the 26 adjacency maps from verify.py. Recomputes transitions and path gains.
"""
import csv
import hashlib
from fractions import Fraction as Q
from math import fsum, log, log1p
from pathlib import Path
from verify import ALL, LEAVES, ROOT

file = Path(__file__).with_name("scores.csv")
assert hashlib.sha256(file.read_bytes()).hexdigest() == "2ee3101aeaf150eb0daee680010c74542d86f48b056deeeb0b66fede43a81e58"
factor = -10 * log(.9)
count = full = missing = compared = 0
max_error = 0.
with file.open(encoding="utf8", newline="") as stream:
    for row in csv.DictReader(stream):
        x = [Q(float(row[i])) for i in 'ABCD']
        shift = int(row["rotation"]) if row["task"] == "ag_news" else 0
        x = x[shift:] + x[:shift]
        den = max(i.denominator for i in x)
        masses = {u: int(v * den) for u, v in zip(LEAVES, x)}
        assert all(Q(masses[u], den) == v for u, v in zip(LEAVES, x))
        m = {node: sum(masses[i] for i in LEAVES if node & i) for node in range(1, ROOT + 1)}
        w = {i: Q(m[i], m[ROOT]) for i in LEAVES}
        order = sorted(w, key=lambda i: (-w[i], i))
        k = next(j for j in range(1,5) if 10*w[order[j-1]] >= 9*sum(w[i] for i in order[j-1:]))
        head = set(order[:k])
        a, D = w[order[k-1]], 1 - sum(w[i] for i in head)
        JH = float(a+D) * log1p(D/a)
        hitH = sum(w[i]**2 for i in head) + D*a
        costs = []
        for tree in ALL.values():
            stack = [(ROOT, Q(1), Q(1))]
            leaves, local = {}, []
            while stack:
                node, visit, gain = stack.pop()
                if node in w:
                    assert visit == w[node]*gain
                    leaves[node] = visit
                    continue
                children = sorted(tree[node], key=lambda i: (-m[i], i & -i))
                # Remove lightest children while the rest still meet the threshold.
                kept = m[node]
                while 10*(kept-m[children[-1]]) >= 9*m[node]:
                    kept -= m[children.pop()]
                local.append(float(visit)*log1p((m[node]-kept)/kept))
                for i in children:
                    stack.append((i, visit*Q(m[i], kept), gain*Q(m[node], kept)))
            assert set(leaves) <= head and sum(leaves.values()) == 1
            J = fsum(float(f)*log1p((f-w[i])/w[i]) for i, f in leaves.items())
            error = abs(fsum(local)-J)
            assert error < 1e-14
            max_error = max(max_error, error)
            costs.append(J)
            if set(leaves) == head:
                full += 1
                diff = sum(f*w[i] for i, f in leaves.items()) - hitH
                assert diff == sum((f-w[i])*(w[i]-a) for i,f in leaves.items()) >= 0
            else:
                missing += 1
                assert J > JH
                if D > 0:
                    assert J/JH > 1/(-log(.9))
                    compared += 1
        assert -1e-14 <= JH-min(costs) <= (factor-1)*float(D)+1e-14
        assert D <= Q(1, 9*k+1)
        count += 1
assert (count, full, missing, compared) == (5120, 103561, 29559, 1616)
print("Source vectors", count)
print("Path products and local KL", full+missing, "max absolute residual in nats", max_error)
print("Full-prefix independent-match identities (rational)", full)
print("Incomplete strict cost checks", missing, "of which positive D for (12)", compared)
print("Original size-dependent additive estimate", count)
