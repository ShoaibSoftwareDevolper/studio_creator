"""Keep source text out of job errors."""

from personalstudio.core.errors import StudioError


class TypeFailure(StudioError):
    def __init__(self, reason, subject=""):
        self.code = reason if reason.startswith("CAPTION_") else "TYPOGRAPHY_" + reason
        super().__init__(
            self.code.replace("_", " ").lower(),
            operation="typography",
            details={"subject": subject},
            next_step="Check the indicated layer or cue, pinned fonts, text bounds and timing.",
        )


def require(ok, reason, subject=""):
    if not ok:
        raise TypeFailure(reason, subject)
