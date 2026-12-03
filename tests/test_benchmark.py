from batch_gate.benchmark import evaluate, train


def test_training_and_evaluation_replay():
    table = train(40)
    assert table == train(40)
    assert any(any(values) for values in table.values())
    scores = evaluate(table, range(20000, 20005))
    assert scores == evaluate(table, range(20000, 20005))
    assert all(len(group) == 5 for group in scores.values())
