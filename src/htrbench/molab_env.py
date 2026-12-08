"""Interpreter selection shared by the molab notebook and its tests."""

from __future__ import annotations

from collections.abc import Sequence


def selects_isolated_python(command: str, tokens: Sequence[str]) -> bool:
    """Whether a CLI invocation must run in the isolated paddle environment.

    ``paddle-parity`` always does. ``benchmark`` does when the model is
    ``paddleocr``, which is also the CLI default when ``--model`` is absent.
    Every other command or model stays in the main environment.
    """
    if command == "paddle-parity":
        return True
    if command != "benchmark":
        return False
    for index, token in enumerate(tokens):
        if token == "--model" and index + 1 < len(tokens):
            return tokens[index + 1] == "paddleocr"
        if token.startswith("--model="):
            return token.split("=", 1)[1] == "paddleocr"
    return True


__all__ = ["selects_isolated_python"]
