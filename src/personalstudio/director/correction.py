"""Opt-in contrast correction for the flat interview title, measured on decoded pixels."""

import io
from pathlib import Path

from personalstudio.editorial import service
from personalstudio.editorial.speech import check, verified

from .models import Revision


def contrast(image, start, x, size, width):
    from PIL import Image

    with Image.open(io.BytesIO(image), formats=["JPEG"]) as im:
        check(im.size == (1920, 720), "Select the landscape strip")
        xx = start % 3 * 640 + round(x / 3)
        yy = start // 3 * 360 + 135
        region = im.crop(
            (xx, yy, xx + min(150, round(width / 3) + 2), yy + min(43, round(size * 1.3 / 3)))
        ).convert("L")
        hist = region.histogram()

        def quantile(p):
            total = 0
            for i, v in enumerate(hist):
                total += v
                if total >= sum(hist) * p:
                    return i
            return 255

        lo, hi = quantile(0.05), quantile(0.985)
        return dict(low=lo, high=hi, spread=hi - lo)


def measure(d):
    b = d.b
    check(
        len([s for s in b.scenes if s.layout != "footage"]) == 1
        and b.scenes[0].layout == "title"
        and b.kind == "dialogue",
        "Select one opening title over footage",
    )
    s = b.scenes[0]
    qa = d["qa"]
    marks = qa["summary"]["marks"]
    i = next((i for i, k in enumerate(marks) if s.start + 18 <= k < s.end - 8), None)
    check(i is not None, "No fully held title sampled. Inspect manually")
    fit = d["art-" + s.id]["corrections"][-1]
    data = verified(d.lib, Path(qa["folder"]) / "review.jpg", qa["files"]["review.jpg"])
    sample = contrast(data, i, b.style.margin, fit["size"], fit["pixels"])
    return dict(
        **sample,
        scene=s.id,
        frame=marks[i],
        revision=d.rid,
        review=qa["job"],
        severity="legibility risk" if sample["spread"] < 55 else "inspect",
        ink=b.style.ink,
    )


def correct(d, rid, apply=False):
    check(d.head() == rid, "Select active decision")
    run = d.run(rid=rid, verify=True)
    check(run["state"] == "COMPLETED", "Complete the review first")
    initial = measure(d)
    b = d.b
    history = [initial]
    candidate = None
    if initial["spread"] < 55:
        candidate = "#FFF8E9" if initial["high"] < 135 else "#101419"
    result = dict(
        before=rid, history=history, proposed_ink=candidate, approval=None, next="inspect manually"
    )
    if apply and candidate and b.passes and b.style.ink != candidate:
        check(
            not b.brand
            and not b.pending
            and b.origins.get("style") in ("assistant", "inferred", "default"),
            "Protected style. Request manual review",
        )
        st = service.store(d.lib, d.p)
        check(not st._approval(d["edit"]["revision"]), "Preserve approved edit")
        style = b.style.model_dump()
        style.update(ink=candidate)
        req = Revision(
            parent=rid,
            feedback=f"Local contrast check on frame {initial['frame']}. Spread {initial['spread']} codes. Test one alternative headline ink.",
            changes={"style": style},
        )
        result["change"] = d.update(r=req)
        out = d.run(rid=result["change"]["revision"])
        result["run"] = out
        if out["state"] == "COMPLETED":
            after = measure(d)
            history.append(after)
            result["improved"] = after["spread"] >= 55 and after["spread"] > initial["spread"]
    result["record"] = d.save("corrections", dict(project=d.p.id, **result))
    return result
