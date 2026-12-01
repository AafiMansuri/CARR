"""Convert a Pydantic model into a *strict* JSON schema for structured output.

Strict mode (OpenAI-style, used by OpenRouter) requires every object to list ALL its
properties as required and set additionalProperties=false. Optional fields therefore become
"required but nullable": Pydantic already emits `anyOf: [{type: X}, {type: null}]` for
`X | None`, so we only add the field to `required` and drop its `default`.
"""

from pydantic import BaseModel

_DROP = ("title", "default")  # cosmetic or unsupported in strict mode


def _fix(node) -> None:
    if isinstance(node, list):
        for x in node:
            _fix(x)
        return
    if not isinstance(node, dict):
        return
    for k in _DROP:
        node.pop(k, None)
    props = node.get("properties")
    if isinstance(props, dict):
        node["required"] = list(props)
        node["additionalProperties"] = False
        for p in props.values():  # recurse into each property's schema, not the name map
            _fix(p)
    if "$defs" in node:
        for d in node["$defs"].values():
            _fix(d)
    for k in ("items", "anyOf", "allOf", "oneOf", "prefixItems"):
        if k in node:
            _fix(node[k])


def strict_json_schema(model: type[BaseModel]) -> dict:
    """The `json_schema` object for `response_format={"type": "json_schema", ...}`."""
    schema = model.model_json_schema()
    _fix(schema)
    return {"name": model.__name__, "strict": True, "schema": schema}
