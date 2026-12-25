"""Run the same command as the installed enerzyme entry point."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
