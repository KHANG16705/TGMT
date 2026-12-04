"""Kiểm tra xác nhận bước theo thời gian phát, không dùng đoạn tương lai."""
import json
from pathlib import Path

from fsm import load_config
from pipeline.playback import build_playback_html, build_playback_snapshots

ROOT = Path(__file__).resolve().parents[1]


def test_playback_confirms_only_at_end_and_can_rewind():
    cfg = load_config()
    raw = json.loads((ROOT / 'fsm_config.json').read_text())
    rows = [('v', 0., 2., 'rubbing_hands', .95, 'ok'),
            ('v', 2., 4., 'donning_gloves', .95, 'ok')]
    states = build_playback_snapshots('v', rows, 4., cfg, raw)
    def at(t):
        return next(s for s in reversed(states) if s['time'] <= t)
    assert at(0)['steps'][0]['status'] == 'Đang thực hiện'
    assert at(1.8)['steps'][0]['status'] == 'Đang thực hiện'
    assert at(2)['steps'][0]['status'] == 'Đã hoàn thành'
    assert at(2)['steps'][1]['status'] == 'Đang thực hiện'
    assert at(4)['steps'][1]['status'] == 'Đã hoàn thành'
    assert at(0)['steps'][1]['status'] == 'Chưa thực hiện'


def test_playback_defers_wrong_order_decision_until_following_action():
    cfg = load_config()
    rows = [('v', 0., 1., 'rubbing_hands', .95, 'ok'),
            ('v', 1., 2., 'donning_gloves', .95, 'ok'),
            ('v', 2., 5., 'placing_gauze', .95, 'ok'),
            ('v', 5., 7., 'wiping_wound', .95, 'ok')]
    states = build_playback_snapshots('v', rows, 7., cfg, {})
    before = next(s for s in reversed(states) if s['time'] < 5)
    after = next(s for s in reversed(states) if s['time'] <= 5)
    assert not before['alerts']
    assert any(a['label'] == cfg.alert_types['wrong_order'] for a in after['alerts'])
    assert not any(a['label'] == cfg.alert_types['skipped_step'] for s in states for a in s['alerts'])


def test_playback_payload_escapes_script_and_uses_video_clock():
    html = build_playback_html(b'video', 'clip.mp4', [{'time': 0, 'action': '</script><script>alert(1)</script>'}])
    assert '</script><script>alert(1)' not in html
    assert 'video.currentTime' in html
    assert "'seeked'" in html
