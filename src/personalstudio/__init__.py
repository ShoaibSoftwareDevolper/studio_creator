"""PersonalStudio foundation; optional creative engines are not imported here."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("personalstudio")
except PackageNotFoundError:
    __version__ = "0.2.0"
