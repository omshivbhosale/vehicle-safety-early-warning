import duckdb
import pandas

import pipelines


def test_packages_import():
    assert pandas.__version__
    assert duckdb.__version__
    assert pipelines is not None
