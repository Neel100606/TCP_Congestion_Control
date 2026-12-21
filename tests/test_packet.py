"""Tests for tcp_sim.packet (M1.1)."""

from tcp_sim.packet import PACKET_SIZE_BYTES, Packet


def test_default_size_is_1500_bytes():
    pkt = Packet(packet_id=1, flow_id=0, send_time_ms=0)
    assert pkt.size_bytes == PACKET_SIZE_BYTES == 1500


def test_fields_are_stored():
    pkt = Packet(packet_id=7, flow_id=2, send_time_ms=40, size_bytes=1000)
    assert pkt.packet_id == 7
    assert pkt.flow_id == 2
    assert pkt.send_time_ms == 40
    assert pkt.size_bytes == 1000
