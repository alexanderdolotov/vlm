from thermal_guard import cool_down, should_pause


def pause(paused, state, temp):
    return should_pause(paused, state, temp, max_temp=100, resume_temp=85)


def test_pauses_only_on_a_critical_state_or_a_high_temperature():
    assert not pause(False, 0, 70) and not pause(False, 2, 99)
    assert pause(False, 3, 70) and pause(False, 0, 100)


def test_stays_paused_until_it_has_really_cooled():
    assert pause(True, 1, 90) and pause(True, 2, 60)
    assert not pause(True, 1, 84)


def rest(temps, **kwargs):
    now = [0]
    readings = iter(temps)
    return cool_down(read=lambda: {"cpu_c": next(readings), "gpu_c": 40}, clock=lambda: now[0],
                     sleep=lambda seconds: now.__setitem__(0, now[0] + seconds), **kwargs)[0]


def test_cool_down_waits_for_the_minimum_then_for_the_target():
    assert rest([50] * 20, min_seconds=20, target_c=65) == 20  # already cool: still rests the minimum
    assert rest([90, 90, 90, 90, 90, 80, 60], min_seconds=10, target_c=65) == 30
    assert rest([90] * 20, min_seconds=10, target_c=65, max_seconds=40) == 40  # gives up waiting
