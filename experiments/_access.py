"""Observe matrix multiplications without including instrumentation in timing."""


class MatrixAccess:
    def __init__(self, matrix, operations=None, transposed=False):
        self.matrix = matrix
        self.operations = [] if operations is None else operations
        self.transposed = transposed
        self.shape = matrix.shape
        self.dtype = matrix.dtype

    @property
    def T(self):
        return MatrixAccess(self.matrix.T, self.operations, not self.transposed)

    def __matmul__(self, block):
        result = self.matrix @ block
        width = 1 if block.ndim == 1 else block.shape[1]
        self.operations.append(("AT" if self.transposed else "A", width))
        return result

    def summary(self):
        return {
            "passes": len(self.operations),
            "block_columns": sum(width for _, width in self.operations),
            "operations": "|".join(f"{side}:{width}" for side, width in self.operations),
        }
