"""Column vectors in a top-left, positive down canvas. Never hash the evaluated floats."""

from math import cos, radians, sin


def multiply(a, b):
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3)
    )


def local(t):
    x, y = t.position
    ax, ay = t.anchor
    sx, sy = (v / 1000 for v in t.scale)
    theta = radians(t.rotation / 1000)
    a, b, c, d = cos(theta) * sx, -sin(theta) * sy, sin(theta) * sx, cos(theta) * sy
    return ((a, b, x - a * ax - b * ay), (c, d, y - c * ax - d * ay), (0, 0, 1))


def world(scene, node_id):
    nodes = {n.id: n for n in scene.nodes}
    result = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    for _ in range(32):
        node = nodes[node_id]
        result = multiply(local(node.transform), result)
        if node.parent is None:
            return result
        node_id = node.parent
    raise ValueError("Hierarchy depth exceeded")


def evaluate(curve, frame, rate=None):
    from .models import Motion
    from .motion import sample

    if rate is None:
        if isinstance(curve, Motion):
            raise ValueError("Explicit FPS required")
        if type(frame) is not int:
            raise ValueError("Expected integer local frame")
        # Preserve legacy diagnostic rejection of unevaluated descriptors.
        for a, b in zip(curve.keys, curve.keys[1:], strict=False):
            if a.frame < frame < b.frame and a.interpolation not in ("linear", "hold"):
                raise NotImplementedError(a.interpolation)
        rate = 1
    return sample(curve, frame, rate)
