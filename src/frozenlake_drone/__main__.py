"""Allow invoking the package via `python -m frozenlake_drone`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
