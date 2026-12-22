"""Supervised static candidate worker. Input descriptors are supplied by the service."""

import json
import os
import time
from contextlib import ExitStack
from pathlib import Path

from .models import Recipe
from .raster import compose, configure_worker, validate


def main():
    configure_worker()
    root = Path.cwd()
    request = json.loads(Path("request.json").read_bytes())
    with ExitStack() as stack:
        sources = {
            k: stack.enter_context(os.fdopen(fd, "rb", closefd=False))
            for k, fd in request["sources"].items()
        }
        start = time.monotonic()
        layers = []
        if request.get("recipe"):
            recipe = Recipe.model_validate(request["recipe"])
            layers = compose(recipe, sources, root)
        drawn = time.monotonic()
        metadata = {"original": validate(root / request["original"], True)}
        for layer in layers:
            if "file" in layer:
                metadata[layer["file"]] = validate(root / layer["file"])
        Path("result.json").write_text(
            json.dumps(
                dict(
                    layers=layers,
                    files=metadata,
                    render_seconds=drawn - start,
                    validation_seconds=time.monotonic() - drawn,
                ),
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
