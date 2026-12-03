import importlib.util
import runpy


def test_benchmark_entry_point(capsys):
    script = importlib.util.find_spec("batch_gate.benchmark").origin
    runpy.run_path(script, run_name="__main__")
    rows = capsys.readouterr().out.splitlines()
    assert [row.split()[0] for row in rows] == ["random", "rule", "learned"]
    for row in rows:
        assert float(row.split("episode SD=")[1]) > 0
