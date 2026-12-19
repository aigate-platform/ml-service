from pathlib import Path
import yaml
from jsonschema import Draft202012Validator, FormatChecker

spec = yaml.safe_load(Path(__file__).with_name("ml.yaml").read_text(encoding="utf8"))


def validator(schema):
    return Draft202012Validator(
        {"components": spec["components"]["schemas"] and spec["components"], **schema},
        format_checker=FormatChecker(),
    )


def schema(name):
    return validator(spec["components"]["schemas"][name])


routes = spec["paths"]
inputs = {
    path: validator(op["post"]["requestBody"]["content"]["application/json"]["schema"])
    for path, op in routes.items()
}
outputs = {
    path: validator(
        op["post"]["responses"]["200"]["content"]["application/json"]["schema"]
    )
    for path, op in routes.items()
}
