"""Retry decisions available to callers of the standalone client."""

import pytest

from llmaccess import (
    FATAL_ERRORS,
    RETRYABLE_ERRORS,
    ModelAuthenticationError,
    ModelBadRequestError,
    ModelConfigError,
    ModelError,
    ModelProviderError,
    ModelRateLimitError,
    ModelResponseError,
    ModelTimeoutError,
    is_retryable,
)


@pytest.mark.parametrize('error_type', RETRYABLE_ERRORS)
def test_transient_errors_are_retryable(error_type):
    assert is_retryable(error_type('transient'))


@pytest.mark.parametrize('error_type', FATAL_ERRORS)
def test_fatal_errors_are_not_retryable(error_type):
    assert not is_retryable(error_type('fatal'))


@pytest.mark.parametrize('error', [ModelError('unknown'), ModelResponseError('invalid'), RuntimeError('unexpected')])
def test_other_errors_are_not_implicitly_retried(error):
    assert not is_retryable(error)


def test_rate_limit_preserves_server_retry_after():
    error = ModelRateLimitError('rate limited', retry_after=7.5)
    assert error.retry_after == 7.5
    assert is_retryable(error)


def test_retry_policy_contains_expected_types():
    assert RETRYABLE_ERRORS == (ModelTimeoutError, ModelRateLimitError, ModelProviderError)
    assert FATAL_ERRORS == (ModelAuthenticationError, ModelBadRequestError, ModelConfigError)
