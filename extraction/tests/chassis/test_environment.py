"""Settings readers over an environment mapping: given, absent, or invalid with its name."""

import pytest

from scene_rag.extraction.chassis.environment import optional_count, optional_number, require


class TestGivenRequire:
    """A required variable."""

    def test_when_set_then_value_returned(self) -> None:
        assert require({"A": "x"}, "A", "Set it.") == "x"

    @pytest.mark.parametrize("environ", [{}, {"A": ""}], ids=["unset", "empty"])
    def test_when_unset_or_empty_then_error_names_it_with_hint(
        self, environ: dict[str, str]
    ) -> None:
        with pytest.raises(RuntimeError, match=r"^A is not set\. Set it\.$"):
            require(environ, "A", "Set it.")


class TestGivenOptionalNumber:
    """An optional number."""

    @pytest.mark.parametrize("environ", [{}, {"N": ""}], ids=["unset", "empty"])
    def test_when_unset_or_empty_then_none(self, environ: dict[str, str]) -> None:
        assert optional_number(environ, "N") is None

    @pytest.mark.parametrize(("value", "expected"), [("2.5", 2.5), ("30", 30.0), ("-1", -1.0)])
    def test_when_numeric_then_float(self, value: str, expected: float) -> None:
        assert optional_number({"N": value}, "N") == expected

    def test_when_not_numeric_then_error_names_variable_and_value(self) -> None:
        with pytest.raises(ValueError, match=r"^N must be a number, not 'soon'$"):
            optional_number({"N": "soon"}, "N")


class TestGivenOptionalCount:
    """An optional whole number with a lower bound."""

    @pytest.mark.parametrize("environ", [{}, {"C": ""}], ids=["unset", "empty"])
    def test_when_unset_or_empty_then_none(self, environ: dict[str, str]) -> None:
        assert optional_count(environ, "C", minimum=1) is None

    @pytest.mark.parametrize(("value", "minimum"), [("1", 1), ("0", 0), ("8", 1)])
    def test_when_at_or_above_minimum_then_int(self, value: str, minimum: int) -> None:
        assert optional_count({"C": value}, "C", minimum=minimum) == int(value)

    @pytest.mark.parametrize("value", ["0", "-3", "two", "1.5"])
    def test_when_below_minimum_or_not_whole_then_error_names_variable_and_value(
        self, value: str
    ) -> None:
        message = f"^C must be a whole number of at least 1, not '{value}'$"
        with pytest.raises(ValueError, match=message):
            optional_count({"C": value}, "C", minimum=1)
