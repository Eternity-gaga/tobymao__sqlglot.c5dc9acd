from __future__ import annotations

import typing as t

import sqlglot
from sqlglot import expressions as exp
from sqlglot.dataframe.sql.types import DataType
from sqlglot.dialects import Spark
from sqlglot.helper import flatten, is_iterable

if t.TYPE_CHECKING:
    from sqlglot.dataframe.sql._typing import ColumnOrLiteral
    from sqlglot.dataframe.sql.window import WindowSpec

class Column:
    def __init__(self, expression: t.Optional[t.Union[ColumnOrLiteral, exp.Expression]]):
        if expression is None:
            self.expression = exp.Column(this="")
        elif isinstance(expression, Column):
            self.expression = expression.expression.copy()
        elif isinstance(expression, exp.Expression):
            self.expression = expression.copy()
        else:
            self.expression = exp.Literal(this=expression, is_string=isinstance(expression, str))

    def __repr__(self):
        return f"Column<{self.expression.sql()}>"

    def __hash__(self):
        return hash(self.expression.sql())

    def __eq__(self, other: ColumnOrLiteral) -> Column:
        return self.binary_op(exp.EQ, other)

    def __ne__(self, other: ColumnOrLiteral) -> Column:
        return self.binary_op(exp.NEQ, other)

    def __gt__(self, other: ColumnOrLiteral) -> Column:
        return self.binary_op(exp.GT, other)

    def __ge__(self, other: ColumnOrLiteral) -> Column:
        return self.binary_op(exp.GTE, other)

    def __lt__(self, other: ColumnOrLiteral) -> Column:
        return self.binary_op(exp.LT, other)

    def __le__(self, other: ColumnOrLiteral) -> Column:
        return self.binary_op(exp.LTE, other)

    def __and__(self, other: ColumnOrLiteral) -> Column:
        return self.binary_op(exp.And, other)

    def __or__(self, other: ColumnOrLiteral) -> Column:
        return self.binary_op(exp.Or, other)

    def __mod__(self, other: ColumnOrLiteral) -> Column:
        return self.binary_op(exp.Mod, other)

    def __add__(self, other: ColumnOrLiteral) -> Column:
        return self.binary_op(exp.Add, other)

    def __sub__(self, other: ColumnOrLiteral) -> Column:
        return self.binary_op(exp.Sub, other)

    def __mul__(self, other: ColumnOrLiteral) -> Column:
        return self.binary_op(exp.Mul, other)

    def __truediv__(self, other: ColumnOrLiteral) -> Column:
        return self.binary_op(exp.Div, other)

    def __div__(self, other: ColumnOrLiteral) -> Column:
        return self.binary_op(exp.Div, other)

    def __neg__(self) -> Column:
        return self.unary_op(exp.Neg)

    def __radd__(self, other: ColumnOrLiteral) -> Column:
        return self.inverse_binary_op(exp.Add, other)

    def __rsub__(self, other: ColumnOrLiteral) -> Column:
        return self.inverse_binary_op(exp.Sub, other)

    def __rmul__(self, other: ColumnOrLiteral) -> Column:
        return self.inverse_binary_op(exp.Mul, other)

    def __rdiv__(self, other: ColumnOrLiteral) -> Column:
        return self.inverse_binary_op(exp.Div, other)

    def __rtruediv__(self, other: ColumnOrLiteral) -> Column:
        return self.inverse_binary_op(exp.Div, other)

    def __rmod__(self, other: ColumnOrLiteral) -> Column:
        return self.inverse_binary_op(exp.Mod, other)

    def __pow__(self, power: ColumnOrLiteral, modulo=None):
        return self.binary_op(exp.Pow, power)

    def __rpow__(self, power: ColumnOrLiteral):
        return self.inverse_binary_op(exp.Pow, power)

    def __invert__(self):
        return self.unary_op(exp.Not)

    def __rand__(self, other: ColumnOrLiteral) -> Column:
        return self.inverse_binary_op(exp.And, other)

    def __ror__(self, other: ColumnOrLiteral) -> Column:
        return self.inverse_binary_op(exp.Or, other)

    @classmethod
    def ensure_col(cls, value: t.Optional[t.Union[ColumnOrLiteral, exp.Expression]]):
        if isinstance(value, Column):
            return value
        return Column(value)

    @classmethod
    def ensure_cols(cls, args: t.List[t.Union[ColumnOrLiteral, exp.Expression]]) -> t.List[Column]:
        return [cls.ensure_col(arg) for arg in args]

    @classmethod
    def _lit(cls, value: ColumnOrLiteral) -> Column:
        return Column(exp.Literal(this=value, is_string=isinstance(value, str)))

    @classmethod
    def invoke_anonymous_function(cls, column: t.Optional[ColumnOrLiteral], func_name: str, *args: t.Optional[ColumnOrLiteral]) -> Column:
        column = cls.ensure_col(column)
        args = [cls.ensure_col(arg) for arg in args]
        return Column(exp.Anonymous(this=func_name, expressions=[column.expression] + [arg.expression for arg in args]))

    @classmethod
    def invoke_expression_over_column(cls, column: t.Optional[ColumnOrLiteral], callable_expression: t.Callable, **kwargs) -> Column:
        column = cls.ensure_col(column)
        return Column(callable_expression(column.expression, **kwargs))

    def binary_op(self, klass: t.Callable, other: ColumnOrLiteral, **kwargs) -> Column:
        other = self.ensure_col(other)
        return Column(klass(this=self.expression, expression=other.expression, **kwargs))

    def inverse_binary_op(self, klass: t.Callable, other: ColumnOrLiteral, **kwargs) -> Column:
        other = self.ensure_col(other)
        return Column(klass(this=other.expression, expression=self.expression, **kwargs))

    def unary_op(self, klass: t.Callable, **kwargs) -> Column:
        return Column(klass(this=self.expression, **kwargs))

    @property
    def is_alias(self):
        return isinstance(self.expression, exp.Alias)

    @property
    def is_column(self):
        return isinstance(self.expression, exp.Column)

    @property
    def column_expression(self) -> exp.Column:
        if isinstance(self.expression, exp.Column):
            return self.expression
        return exp.Column(this=self.expression)

    @property
    def alias_or_name(self) -> str:
        if isinstance(self.expression, exp.Alias):
            return self.expression.alias
        if isinstance(self.expression, exp.Column):
            return self.expression.this
        return ""

    @classmethod
    def ensure_literal(cls, value) -> Column:
        if isinstance(value, Column):
            return value
        return cls._lit(value)

    def copy(self) -> Column:
        return Column(self.expression.copy())

    def set_table_name(self, table_name: str, copy=False) -> Column:
        if copy:
            new_col = self.copy()
            new_col.set_table_name(table_name)
            return new_col
        if isinstance(self.expression, exp.Column):
            self.expression.args["table"] = exp.Identifier(this=table_name)
        return self

    def sql(self, **kwargs) -> str:
        return self.expression.sql(**kwargs)

    def alias(self, name: str) -> Column:
        return Column(exp.Alias(this=self.expression, alias=exp.Identifier(this=name)))

    def asc(self) -> Column:
        return Column(exp.Ordered(this=self.expression, desc=False))

    def desc(self) -> Column:
        return Column(exp.Ordered(this=self.expression, desc=True))

    asc_nulls_first = asc

    def asc_nulls_last(self) -> Column:
        return Column(exp.Ordered(this=self.expression, desc=False, nulls_first=False))

    def desc_nulls_first(self) -> Column:
        return Column(exp.Ordered(this=self.expression, desc=True, nulls_first=True))

    desc_nulls_last = desc

    def when(self, condition: Column, value: t.Any) -> Column:
        return Column(exp.If(this=condition.expression, true=self.ensure_literal(value).expression, false=self.expression))

    def otherwise(self, value: t.Any) -> Column:
        return Column(exp.If(this=exp.Or(this=exp.Is(this=self.expression, expression=exp.Null())), true=self.ensure_literal(value).expression, false=self.expression))

    def isNull(self) -> Column:
        return self.unary_op(exp.Is, expression=exp.Null())

    def isNotNull(self) -> Column:
        return self.unary_op(exp.Is, expression=exp.Not(this=exp.Null()))

    def cast(self, dataType: t.Union[str, DataType]):
        if isinstance(dataType, DataType):
            dataType = str(dataType)
        return Column(exp.Cast(this=self.expression, to=exp.DataType(this=dataType)))

    def startswith(self, value: t.Union[str, Column]) -> Column:
        if isinstance(value, str):
            value = self._lit(value)
        return self.binary_op(exp.StartsWith, value)

    def endswith(self, value: t.Union[str, Column]) -> Column:
        if isinstance(value, str):
            value = self._lit(value)
        return self.binary_op(exp.EndsWith, value)

    def rlike(self, regexp: str) -> Column:
        return self.binary_op(exp.RegexpLike, self._lit(regexp))

    def like(self, other: str):
        return self.binary_op(exp.Like, self._lit(other))

    def ilike(self, other: str):
        return self.binary_op(exp.ILike, self._lit(other))

    def substr(self, startPos: t.Union[int, Column], length: t.Union[int, Column]) -> Column:
        start_col = self.ensure_literal(startPos) if isinstance(startPos, int) else startPos
        length_col = self.ensure_literal(length) if isinstance(length, int) else length
        return Column(exp.Substring(this=self.expression, start=start_col.expression, length=length_col.expression))

    def isin(self, *cols: t.Union[ColumnOrLiteral, t.Iterable[ColumnOrLiteral]]):
        if len(cols) == 1 and is_iterable(cols[0]):
            cols = cols[0]
        cols = [self.ensure_literal(col) for col in cols]
        return Column(exp.In(this=self.expression, expressions=[col.expression for col in cols]))

    def between(self, lowerBound: t.Union[ColumnOrLiteral], upperBound: t.Union[ColumnOrLiteral]) -> Column:
        lower = self.ensure_literal(lowerBound)
        upper = self.ensure_literal(upperBound)
        return Column(exp.Between(this=self.expression, low=lower.expression, high=upper.expression))

    def over(self, window: WindowSpec) -> Column:
        window_expression = window.expression.copy()
        window_expression.set("this", self.column_expression)
        return Column(window_expression)

    def over(self, window: WindowSpec) -> Column:
        window_expression = window.expression.copy()
        window_expression.set("this", self.column_expression)
        return Column(window_expression)
