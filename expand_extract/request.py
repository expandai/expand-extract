"""An extraction request and the check of a decoded value against its field's type.

A request is a document as plain text (`state`), typed fields, and an optional reference date (the Extract Index request
format). The field options are the ones the models were trained on; anything else is refused rather than passed to a model
that never saw it.
"""
import re
from datetime import date, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

FieldType = Literal['text', 'number', 'date', 'time', 'datetime', 'duration', 'list']
ItemType = Literal['text', 'number', 'date']
# The reply is a JSON object keyed by field name and the prompt lists fields by name: no quotes, backslashes or control
# characters in names.
FieldName = Annotated[str, StringConstraints(pattern=r'^[^"\\\x00-\x1f]{1,128}$')]


class FieldSpec(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

    type: FieldType
    items: ItemType | None = None
    unit: str | None = None
    decimals: int | None = Field(default=None, ge=0, le=12)
    integer: bool | None = None
    instructions: str | None = None

    @model_validator(mode='after')
    def _items_only_for_lists(self):
        assert (self.type == 'list') == (self.items is not None), 'a list field needs `items`, and only a list field has them'
        return self

    def as_request(self) -> dict[str, Any]:
        """The spec as the model's prompt reads it: only the options that are set."""
        return self.model_dump(exclude_none=True)


class ExtractRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

    state: str = Field(min_length=1)
    fields: dict[FieldName, FieldSpec] = Field(min_length=1, max_length=64)
    reference_date: date | None = Field(default=None, strict=False)  # "YYYY-MM-DD" from JSON

    def as_request(self) -> dict[str, Any]:
        """The request dict the decoder reads."""
        out: dict[str, Any] = {'state': self.state, 'fields': {name: spec.as_request() for name, spec in self.fields.items()}}
        if self.reference_date is not None:
            out['reference_date'] = self.reference_date.isoformat()
        return out


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _written_as(*forms: tuple[str, str]):
    """A check that a value is a string in one of `forms` (digits pattern, strptime format): exactly those digits, and a
    real date or time."""

    def fits(value: Any) -> bool:
        if not isinstance(value, str):
            return False
        for pattern, form in forms:
            if re.fullmatch(pattern, value):
                try:
                    datetime.strptime(value, form)
                    return True
                except ValueError:  # the digits of a date that does not exist
                    return False
        return False

    return fits


# The JSON value of each type: dates and times as ISO strings (seconds allowed), durations as a number in the field's unit.
_FITS = {
    'text': lambda v: isinstance(v, str),
    'number': _is_number,
    'duration': _is_number,
    'date': _written_as((r'\d{4}-\d{2}-\d{2}', '%Y-%m-%d')),
    'time': _written_as((r'\d{2}:\d{2}', '%H:%M'), (r'\d{2}:\d{2}:\d{2}', '%H:%M:%S')),
    'datetime': _written_as((r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}', '%Y-%m-%dT%H:%M'), (r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}', '%Y-%m-%dT%H:%M:%S')),
}


def value_fits(spec: dict[str, Any], value: Any) -> bool:
    """Whether a decoded value is null or a value of the field's type (a list: of its item type, no nulls)."""
    if value is None:
        return True
    if spec['type'] == 'list':
        return isinstance(value, list) and all(item is not None and _FITS[spec['items']](item) for item in value)
    return _FITS[spec['type']](value)
