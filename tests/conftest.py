"""Keep the opt-in FlexAttention path covered by the test suite."""
import os

os.environ.setdefault("LATLM_FLEX_ATTENTION", "1")
