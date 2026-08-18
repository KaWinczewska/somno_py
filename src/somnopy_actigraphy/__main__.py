"""Allow the package to be executed with ``python -m``."""

from .cli import main

raise SystemExit(main())
