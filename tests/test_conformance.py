"""Every declared conversion with a sample in tests/samples, run in real workers."""

from xfc_core.testing import conformance_tests

globals().update(conformance_tests())
