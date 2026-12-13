from backend.app.main import hidden_by_person


def test_zone_covered_by_person_is_hidden():
    assert hidden_by_person((100, 100, 300, 300), [(100, 100, 300, 300)])


def test_far_person_does_not_hide_zone():
    assert not hidden_by_person((100, 100, 200, 200), [(500, 500, 600, 600)])


def test_no_person():
    assert not hidden_by_person((0, 0, 10, 10), [])
