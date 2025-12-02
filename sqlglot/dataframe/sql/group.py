from __future__ import annotations

import typing as t

from sqlglot.dataframe.sql import functions as F
from sqlglot.dataframe.sql.column import Column
from sqlglot.dataframe.sql.operations import Operation, operation

if t.TYPE_CHECKING:
    from sqlglot.dataframe.sql.dataframe import DataFrame


class GroupedData:

    def __init__(self, df: DataFrame, group_by_cols: t.List[Column], last_op: Operation):
        self.df = df
        self.group_by_cols = group_by_cols
        self.last_op = last_op

    def _get_function_applied_columns(self, func_name: str, cols: t.Tuple[str, ...]) -> t.List[Column]:
        if not cols:
            return [getattr(F, func_name)().alias(func_name)]
        return [getattr(F, func_name)(Column(col)).alias(f"{func_name}({col})") for col in cols]

    @operation(Operation.SELECT)
    def agg(self, *exprs: t.Union[Column, t.Dict[str, str]]) -> DataFrame:
        if not exprs:
            raise ValueError("No expressions provided for aggregation")
        
        if len(exprs) == 1 and isinstance(exprs[0], dict):
            agg_exprs = []
            for col, func in exprs[0].items():
                agg_exprs.append(getattr(F, func)(Column(col)).alias(f"{func}({col})"))
            return self.df.select(*self.group_by_cols, *agg_exprs)
        
        return self.df.select(*self.group_by_cols, *exprs)

    def count(self) -> DataFrame:
        return self.agg(F.count().alias("count"))

    def mean(self, *cols: str) -> DataFrame:
        return self.agg(*self._get_function_applied_columns("avg", cols))

    def avg(self, *cols: str) -> DataFrame:
        return self.mean(*cols)

    def max(self, *cols: str) -> DataFrame:
        return self.agg(*self._get_function_applied_columns("max", cols))

    def min(self, *cols: str) -> DataFrame:
        return self.agg(*self._get_function_applied_columns("min", cols))

    def sum(self, *cols: str) -> DataFrame:
        return self.agg(*self._get_function_applied_columns("sum", cols))

    def pivot(self, *cols: str) -> DataFrame:
        raise NotImplementedError("Pivot operation is not implemented")
