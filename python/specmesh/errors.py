"""Errors a client of SpecMesh can see. Kept free of imports so every layer can use them."""

from __future__ import annotations


class ServerError(Exception):
    """The server failed or could not be reached."""


class ConnectionLost(ServerError):
    """The transport dropped. Nothing is wrong with the request, so it can be resumed."""


class GenerationRejected(ServerError):
    """The server refused the request itself; sending it again unchanged will not help."""

    def __init__(self, message: str, code: str = "request") -> None:
        super().__init__(message)
        self.code = code

    @property
    def overloaded(self) -> bool:
        return self.code == "overloaded"
