"""Tests for tcp_sim.clock (M1.1)."""

import pytest

from tcp_sim.clock import TICK_MS, Clock


def test_clock_starts_at_zero():
    assert Clock().now_ms == 0


def test_one_tick_is_one_millisecond():
    assert TICK_MS == 1


def test_advance_one_tick_by_default():
    clock = Clock()
    assert clock.advance() == 1
    assert clock.now_ms == 1


def test_advance_many_ticks_adds_up():
    clock = Clock()
    clock.advance(10)
    clock.advance(1)
    assert clock.now_ms == 11


def test_advance_1000_ticks_is_1000_ms():
    clock = Clock()
    for _ in range(1000):
        clock.advance()
    assert clock.now_ms == 1000


def test_advance_zero_ticks_does_not_move_time():
    clock = Clock()
    clock.advance(5)
    clock.advance(0)
    assert clock.now_ms == 5


def test_negative_ticks_are_rejected():
    clock = Clock()
    with pytest.raises(ValueError):
        clock.advance(-1)
    assert clock.now_ms == 0  # time unchanged after the error
