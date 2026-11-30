"""A body's captured post expression (``TensorProgram.post``: bias, residual
add, activation, the paired gate * up, the output cast) as a ``@cute.jit``
epilogue callable, so an upstream GEMM's epilogue loop can apply MegaBake's
fused epilogue without its source changing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EpilogueOpAdapter:
    """``source(symbol)`` defines ``@cute.jit symbol(accumulator,
    accumulator_1, o0, o1, tensor_bindings) -> value``: the program's post
    expression at output coordinate (o0, o1), reading epilogue tensors from
    ``tensor_bindings`` (the program's loads after its GEMM operands, in
    order) and cast to the store dtype."""

    program: Any

    def epilogue_loads(self) -> tuple:
        from ..sm100.gemm import epilogue_loads

        return tuple(epilogue_loads(self.program))

    def source(self, symbol: str) -> str:
        from ..sm100.gemm import epilogue_source

        if self.program.post is None:
            raise ValueError("program has no post expression")
        return epilogue_source(self.program, symbol)

    def compile(self, symbol: str = "epilogue"):
        """The callable itself, for kernels built in Python rather than from
        generated source."""
        namespace: dict[str, Any] = {}
        exec("import cutlass\nimport cutlass.cute as cute\n" + self.source(symbol), namespace)  # noqa: S102
        return namespace[symbol]
