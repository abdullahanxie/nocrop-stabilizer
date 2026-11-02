"""L1-optimal camera path (Grundmann et al. 2011, the YouTube stabilizer): minimise |vel|,|acc|,|jerk| of the
stabilised path subject to a per-frame bound on the correction (= how much border must be filled)."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, hstack, vstack, identity, csr_matrix

def diffop(N, k):
    D = identity(N, format="csr")
    for _ in range(k):
        D = (D[1:] - D[:-1])
    return csr_matrix(D)

def l1_path(traj, bound, w=(10.0, 1.0, 100.0)):
    """traj: (N,) raw cumulative camera param; bound: scalar or (N,) max |p - traj|. returns smooth p."""
    N = len(traj); b = np.broadcast_to(bound, (N,)).astype(float)
    Ds = [diffop(N, k) for k in (1, 2, 3)]
    n_e = [D.shape[0] for D in Ds]
    nv = N + sum(n_e)
    c = np.concatenate([np.zeros(N)] + [np.full(n, wk) for n, wk in zip(n_e, w)])
    A, ub = [], []
    off = N
    for D, n in zip(Ds, n_e):
        Z1 = csr_matrix((n, off - N)) if off > N else None
        E = -identity(n, format="csr")
        def row(sign):
            parts = [sign * D]
            if off > N: parts.append(csr_matrix((n, off - N)))
            parts.append(E)
            rest = nv - off - n
            if rest: parts.append(csr_matrix((n, rest)))
            return hstack(parts)
        A += [row(1), row(-1)]; ub += [np.zeros(n), np.zeros(n)]
        off += n
    A = vstack(A).tocsr(); ub = np.concatenate(ub)
    bounds = [(traj[i] - b[i], traj[i] + b[i]) for i in range(N)] + [(0, None)] * sum(n_e)
    r = linprog(c, A_ub=A, b_ub=ub, bounds=bounds, method="highs")
    assert r.status == 0, r.message
    return r.x[:N]
