import numpy as np
import pandas as pd

def make_data(n=900, seed=42):
    """4 classes: a hidden 3-way parity of flags, plus protocol/service/numbers."""
    r = np.random.default_rng(seed)
    f = r.integers(0, 2, (n, 3))
    y = 2 * (f.sum(1) % 2) + r.integers(0, 2, n)
    proto = np.array(["tcp", "udp", "icmp", "tcp"])[y]
    proto = np.where(r.random(n) < 0.1, r.choice(["tcp", "udp", "icmp"], n), proto)
    groups = np.array([["http", "ftp"], ["dns", "ssh"], ["smtp", "telnet"], ["http", "dns"]])
    service = groups[y, r.integers(0, 2, n)]
    service = np.where(r.random(n) < 0.15, [f"rare{i}" for i in r.integers(0, 60, n)], service)
    df = pd.DataFrame({
        "flag_a": np.where(f[:, 0], "A1", "A0"), "flag_b": np.where(f[:, 1], "B1", "B0"),
        "flag_c": np.where(f[:, 2], "C1", "C0"), "protocol": proto, "service": service,
        "bytes": r.normal(np.array([200, 950, 40, 1600])[y], np.array([80, 200, 30, 300])[y]),
        "duration": r.normal(np.array([1.2, 4.5, 0.2, 8.0])[y], 1.0)})
    return df, y
