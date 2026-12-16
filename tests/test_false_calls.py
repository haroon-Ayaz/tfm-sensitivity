import numpy as np

from tfmsens.pod.measure import blank_floor


def test_blank_floor_return_raw_gives_per_level_blanks():
    floors, cases, meas = blank_floor((0.01, 0.05), kind="contact", water_path=0.0, radius=float("inf"),
                                      imagings=("naive",), physics="stub", n_blank=50, return_raw=True)
    assert set(floors["naive"]) == {0.01, 0.05}
    assert len(cases) == 100 and meas["naive"].shape == (100,)
    for lv in (0.01, 0.05):
        m = np.isclose(cases["noise"], lv)
        assert m.sum() == 50
        assert floors["naive"][lv] == np.quantile(meas["naive"][m], 0.99)


def test_blank_floor_default_still_returns_floors_only():
    out = blank_floor((0.01,), kind="contact", water_path=0.0, radius=float("inf"),
                      imagings=("naive",), physics="stub", n_blank=20)
    assert isinstance(out, dict) and 0.01 in out["naive"]
