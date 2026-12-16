"""
SensorField - simulation engine
===============================
Compares two cluster-head (CH) strategies on the REAL node layout stored in
data/wsn_dataset.csv (500 nodes, 200 m x 200 m field, sink at (100, 250)).

  * LEACH : random CH election, every CH transmits straight to the sink.
  * AI    : k-means clustering + score-based CH election + Dijkstra routing
            that avoids low-battery relays.

Run directly for a terminal report:   python simulation.py
"""
import heapq
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

# ---- radio model (first-order, two-ray model; matches the dataset's energy figures) -------------
E_ELEC = 50e-9      # J/bit  transmitter / receiver electronics
E_FS = 10e-12       # J/bit/m^2   free-space amplifier  (d < D0)
E_MP = 0.0013e-12   # J/bit/m^4   multipath amplifier   (d >= D0)
D0 = (E_FS / E_MP) ** 0.5   # crossover distance, about 87.7 m
E_AGG = 5e-9        # J/bit  data aggregation at a CH
PACKET = 4000       # bits
E_INIT = 0.5        # J per sensor
SINK = np.array([100.0, 250.0])
RECLUSTER_EVERY = 25  # rounds between k-means refreshes (AI network)


def e_tx(d):
    """Energy to send one packet over distance d (scalar or array)."""
    d = np.asarray(d, dtype=float)
    amp = np.where(d < D0, E_FS * d ** 2, E_MP * d ** 4)
    return E_ELEC * PACKET + amp * PACKET


E_RX = E_ELEC * PACKET


def load_layout(csv="data/wsn_dataset.csv"):
    """Node positions from the first recorded round of the dataset."""
    df = pd.read_csv(csv)
    first = df[df["round"] == df["round"].min()].sort_values("node_id")
    return first[["x_m", "y_m"]].to_numpy()


@dataclass
class Result:
    name: str
    alive: list
    energy_pct: list
    heads: list
    delivered: list
    frames: list          # sampled snapshots for the animation
    first_dead: int = None
    half_dead: int = None
    all_dead: int = None


# ---- shared helpers ---------------------------------------------------------
def _dist(a, b):
    return np.hypot(*(a - b).T) if a.ndim > 1 else np.hypot(*(a - b))


def _record(res, r, pos, energy, alive, heads, links, stride, n):
    res.alive.append(int(alive.sum()))
    res.energy_pct.append(round(float(energy.clip(0).sum() / (n * E_INIT) * 100), 2))
    res.heads.append(len(heads))
    if res.first_dead is None and alive.sum() < n:
        res.first_dead = r
    if res.half_dead is None and alive.sum() <= n / 2:
        res.half_dead = r
    if r % stride == 0:
        res.frames.append({
            "r": r,
            "e": np.round(energy.clip(0) / E_INIT * 100).astype(int).tolist(),
            "h": [int(h) for h in heads],
            "l": [[int(a), int(b)] for a, b in links],   # b = -1 means sink
            "c": res._cluster.tolist(),
        })


# ---- LEACH ------------------------------------------------------------------
def run_leach(pos, p=0.05, max_rounds=3000, stride=10, seed=1):
    rng = np.random.default_rng(seed)
    n = len(pos)
    energy = np.full(n, E_INIT)
    alive = np.ones(n, bool)
    last_ch = np.full(n, -10 ** 9)
    period = int(round(1 / p))
    res = Result("LEACH", [], [], [], [], [])
    delivered = 0
    for r in range(1, max_rounds + 1):
        if not alive.any():
            break
        thr = p / (1 - p * (r % period))
        elig = alive & (r - last_ch >= period)
        heads = np.where(elig & (rng.random(n) < thr))[0]
        if len(heads) == 0:                       # guarantee at least one head
            heads = np.array([rng.choice(np.where(alive)[0])])
        last_ch[heads] = r
        members = np.where(alive)[0]
        members = members[~np.isin(members, heads)]
        # each member joins nearest head
        dm = np.linalg.norm(pos[members][:, None] - pos[heads][None], axis=2)
        assign = dm.argmin(1)
        cluster = np.full(n, -1)
        cluster[heads] = np.arange(len(heads))
        cluster[members] = assign
        res._cluster = cluster
        energy[members] -= e_tx(dm[np.arange(len(members)), assign])
        counts = np.bincount(assign, minlength=len(heads))
        for i, h in enumerate(heads):
            energy[h] -= counts[i] * (E_RX + E_AGG * PACKET) + e_tx(_dist(pos[h], SINK))
        links = [(h, -1) for h in heads]
        delivered += int(alive.sum())
        alive &= energy > 0
        _record(res, r, pos, energy, alive, heads, links, stride, n)
        res.delivered.append(delivered)
    res.all_dead = len(res.alive)
    return res


# ---- AI framework -----------------------------------------------------------
def head_scores(pos, energy, members, centre):
    """50% battery + 30% closeness to cluster centre + 20% closeness to sink."""
    e = energy[members] / E_INIT
    dc = np.linalg.norm(pos[members] - centre, axis=1)
    ds = np.linalg.norm(pos[members] - SINK, axis=1)
    return (0.5 * e
            + 0.3 * (1 - dc / (dc.max() + 1e-9))
            + 0.2 * (1 - ds / (ds.max() + 1e-9)))


def dijkstra_routes(hpos, henergy):
    """Cheapest route from every head to the sink (Dijkstra from the sink).

    Edge u -> v costs the transmit energy of u plus the receive energy of v,
    multiplied by 1 / (battery ratio of v). A relay with a low battery is
    therefore expensive, so traffic flows through healthy neighbours.
    Returns prev[u] = next hop of head u (-1 = straight to the sink).
    """
    m = len(hpos)
    d_sink = np.linalg.norm(hpos - SINK, axis=1)
    pen = 1.0 / np.maximum(henergy / E_INIT, 0.05)
    dist = np.full(m, np.inf)
    prev = np.full(m, -1)
    done = np.zeros(m, bool)
    pq = [(e_tx(d_sink[i]), i) for i in range(m)]     # first hop: direct to sink
    for c, i in pq:
        dist[i] = c
    heapq.heapify(pq)
    while pq:
        c, v = heapq.heappop(pq)
        if done[v]:
            continue
        done[v] = True
        d_uv = np.linalg.norm(hpos - hpos[v], axis=1)
        alt = e_tx(d_uv) + (E_RX + E_AGG * PACKET) * pen[v] + c
        for u in np.where(~done & (alt < dist - 1e-15))[0]:
            dist[u], prev[u] = alt[u], v
            heapq.heappush(pq, (alt[u], u))
    return prev


def run_ai(pos, k=25, max_rounds=3000, stride=10, seed=1):
    n = len(pos)
    energy = np.full(n, E_INIT)
    alive = np.ones(n, bool)
    res = Result("AI framework", [], [], [], [], [])
    labels = None
    centres = None
    delivered = 0
    for r in range(1, max_rounds + 1):
        if not alive.any():
            break
        idx = np.where(alive)[0]
        kk = min(k, len(idx))
        if labels is None or (r - 1) % RECLUSTER_EVERY == 0 or len(np.unique(labels[idx])) != kk:
            km = KMeans(kk, n_init=1, random_state=seed).fit(pos[idx])
            labels = np.full(n, -1)
            labels[idx] = km.labels_
            centres = km.cluster_centers_
        cluster = np.full(n, -1)
        heads = []
        for c in range(len(centres)):
            mem = np.where(alive & (labels == c))[0]
            if len(mem) == 0:
                continue
            sc = head_scores(pos, energy, mem, centres[c])
            h = mem[sc.argmax()]
            heads.append(h)
            cluster[mem] = len(heads) - 1
        heads = np.array(heads)
        res._cluster = cluster
        counts = np.zeros(len(heads), int)
        for i, h in enumerate(heads):
            mem = np.where((cluster == i) & (np.arange(n) != h))[0]
            counts[i] = len(mem)
            energy[mem] -= e_tx(np.linalg.norm(pos[mem] - pos[h], axis=1))
        prev = dijkstra_routes(pos[heads], energy[heads])
        links = []
        for i, h in enumerate(heads):
            energy[h] -= counts[i] * (E_RX + E_AGG * PACKET)
            u = i
            seen = set()
            while u != -1 and u not in seen:          # walk route to sink
                seen.add(u)
                nxt = prev[u]
                if nxt == -1:
                    energy[heads[u]] -= e_tx(np.linalg.norm(pos[heads[u]] - SINK))
                    if u == i:
                        links.append((heads[u], -1))
                    break
                energy[heads[u]] -= e_tx(np.linalg.norm(pos[heads[u]] - pos[heads[nxt]]))
                energy[heads[nxt]] -= E_RX
                if u == i:
                    links.append((heads[u], heads[nxt]))
                u = nxt
        delivered += int(alive.sum())
        alive &= energy > 0
        _record(res, r, pos, energy, alive, heads, links, stride, n)
        res.delivered.append(delivered)
    res.all_dead = len(res.alive)
    return res


def compare(csv="data/wsn_dataset.csv", k=25, seed=1, stride=10):
    pos = load_layout(csv)
    return run_ai(pos, k=k, seed=seed, stride=stride), run_leach(pos, seed=seed, stride=stride)


if __name__ == "__main__":
    ai, le = compare()
    print(f"{'Network':<14}{'First dead':>11}{'Half dead':>11}{'All dead':>10}{'Readings':>12}")
    for r in (ai, le):
        print(f"{r.name:<14}{r.first_dead:>11}{r.half_dead:>11}{r.all_dead:>10}{r.delivered[-1]:>12}")
