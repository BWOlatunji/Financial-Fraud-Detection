"""Structured exceptions.

Callers can catch one family (`InputValidationError`) to handle "the request
was bad", and another (`ModelError`) to handle "the service is not usable",
instead of parsing error strings.

`InputValidationError` also inherits from `ValueError`, and
`ModelNotFoundError` from `FileNotFoundError`, so code written against the
first version of ``predict.py`` keeps working.
"""


class FraudDetectionError(Exception):
    """Base class for every error raised by this project."""


class ConfigError(FraudDetectionError):
    """The configuration file is missing or malformed."""


# ---------------------------------------------------------------- input ----
class InputValidationError(FraudDetectionError, ValueError):
    """Incoming data cannot be scored. The caller must fix the request."""


class InvalidInputTypeError(InputValidationError):
    """Input is not a pandas DataFrame."""


class EmptyInputError(InputValidationError):
    """Input contains no transaction records."""


class MissingColumnsError(InputValidationError):
    """One or more required columns are absent."""


class MissingValuesError(InputValidationError):
    """A required field is null or blank."""


class UnsupportedTransactionTypeError(InputValidationError):
    """`type` holds a category the model was not trained on."""


class InvalidValueError(InputValidationError):
    """A field is non-numeric, infinite, or outside its valid range."""


# ---------------------------------------------------------------- model ----
class ModelError(FraudDetectionError):
    """Problems with model artifacts."""


class ModelNotFoundError(ModelError, FileNotFoundError):
    """No trained model exists at the requested location / version."""


class ModelIntegrityError(ModelError):
    """The artifact on disk does not match its recorded checksum."""


class DataError(FraudDetectionError):
    """The training dataset is missing or fails schema checks."""
