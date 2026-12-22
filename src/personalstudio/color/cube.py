"""Restricted text .cube dialect. Red is the fastest index."""

import re

import numpy as np

LIMIT = 4_000_000


def parse(data):
    if not data or len(data) > LIMIT:
        raise ValueError("LUT byte budget")
    entries = []
    directives = {}
    n = dim = None
    for line in data.decode("ascii").splitlines():
        if len(line) > 512:
            raise ValueError("LUT line budget")
        tokens = line.partition("#")[0].split()
        if not tokens:
            continue
        op = tokens[0]
        if op in ("TITLE", "DOMAIN_MIN", "DOMAIN_MAX", "LUT_3D_SIZE", "LUT_1D_SIZE"):
            if entries or op in directives:
                raise ValueError("LUT header conflict")
            directives[op] = tokens[1:]
            if op == "TITLE":
                if not re.fullmatch('"[^"]{1,180}"', " ".join(tokens[1:])):
                    raise ValueError("Title")
            elif op.startswith("LUT"):
                if n or len(tokens) != 2 or not tokens[1].isdigit():
                    raise ValueError("LUT dimensions")
                dim = int(op[4])
                n = int(tokens[1])
                if not 2 <= n <= (33 if dim == 3 else 65536):
                    raise ValueError("LUT size")
            elif len(tokens) != 4:
                raise ValueError("Expected RGB domain")
        else:
            if not n or len(tokens) != 3 or len(entries) >= n**dim:
                raise ValueError("Malformed LUT or unsupported directive")
            entries.append(tokens)
    if not n or len(entries) != n**dim:
        raise ValueError("Incomplete table")
    lo = np.array(directives.get("DOMAIN_MIN", [0] * 3), np.float32)
    hi = np.array(directives.get("DOMAIN_MAX", [1] * 3), np.float32)
    rows = np.array(entries, np.float32)
    if not (
        np.isfinite(rows).all()
        and (np.abs(rows) <= 8).all()
        and (hi <= 16).all()
        and (lo >= -16).all()
        and (hi - lo >= 1e-5).all()
    ):
        raise ValueError("Domain or sample out of range")
    return dim, n, lo, hi, rows


def apply(x, table):
    dim, n, lo, hi, rows = table
    out = np.empty_like(x)
    for start in range(0, len(x), 48):
        a = x[start : start + 48]
        pos = np.clip((a - lo) / (hi - lo), 0, 1) * (n - 1)
        base = np.minimum(pos.astype(np.int32), n - 2)
        f = pos - base.astype(np.float32)
        if dim == 1:
            left = rows[base, np.arange(3)]
            y = left + f * (rows[base + 1, np.arange(3)] - left)
        else:
            index = base[..., 0] + n * (base[..., 1] + n * base[..., 2])
            r, g, b = [f[..., i : i + 1] for i in range(3)]

            def plane(i):
                u = rows[i] * (1 - r) + rows[i + 1] * r
                v = rows[i + n] * (1 - r) + rows[i + n + 1] * r
                return u * (1 - g) + v * g

            y = plane(index) * (1 - b) + plane(index + n * n) * b
        out[start : start + len(a)] = y
    return out


def export(grade, size=33):
    from .engine import global_color
    from .models import Finish

    if (
        size not in (17, 33)
        or grade.regions
        or grade.shots
        or grade.exposure
        or grade.finish != Finish()
        or grade.lut
        or grade.bypass
    ):
        raise ValueError("Only original global color operations can be baked")
    grid = np.linspace(0, 1, size, dtype=np.float32)
    v = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1)[..., ::-1].reshape(
        size, -1, 3
    )
    y = global_color(np.ascontiguousarray(v), grade)
    header = f'TITLE "PersonalStudio SDR BT709"\nLUT_3D_SIZE {size}\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n'
    return (
        header + "".join("{:.8f} {:.8f} {:.8f}\n".format(*row) for row in y.reshape(-1, 3))
    ).encode("ascii")
