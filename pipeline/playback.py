"""Phát lại kết quả phân tích với checklist gắn vào đồng hồ video."""
from __future__ import annotations

import base64
from dataclasses import asdict, replace
import json
import mimetypes
from typing import Any

from fsm import FSMConfig, Segment, run_fsm_with_trace
from pipeline.evaluation import build_sop_checklist


def build_playback_snapshots(
    video_id: str, segments: list[Segment], duration_s: float,
    config: FSMConfig, raw_config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Chỉ đưa các đoạn đã tới vào FSM; không kết luận hết video trước thời điểm cuối."""
    rows = sorted((s for s in segments if s[0] == video_id), key=lambda s: (s[1], s[2]))
    # Cập nhật 5 Hz, kèm chính xác các ranh giới đoạn và thời điểm kết thúc.
    times = {i / 5 for i in range(int(duration_s * 5) + 1)}
    times.update(t for s in rows for t in (s[1], s[2]) if t <= duration_s)
    times.add(duration_s)
    snapshots = []
    for time_s in sorted(times):
        visible = [s[:2] + (min(s[2], time_s),) + s[3:] for s in rows if s[1] <= time_s]
        alerts, traces = run_fsm_with_trace(visible, config, finalize=time_s >= duration_s)
        # FSM chỉ tính timeout tới hiện tại, checklist vẫn cần mốc kết thúc thật
        # để không xác nhận hoàn thành đoạn đang chạy.
        ends = {(s[1], s[3]): s[2] for s in rows}
        traces = [replace(t, end_s=ends[(t.start_s, t.action)]) for t in traces]
        items = build_sop_checklist(video_id, time_s, alerts, traces, config, raw_config)
        active = next((s for s in rows if s[1] <= time_s < s[2]), None)
        snapshot = {
            'time': time_s,
            'steps': [asdict(item) for item in items],
            'action': active[3] if active else None,
            'confidence': active[4] if active else None,
            'alerts': [{'label': a[0], 'time': a[1], 'observation': a[2]} for a in alerts if a[1] <= time_s],
        }
        # Các tick không đổi trạng thái không cần gửi xuống trình duyệt.
        if not snapshots or {k: v for k, v in snapshot.items() if k != 'time'} != {k: v for k, v in snapshots[-1].items() if k != 'time'}:
            snapshots.append(snapshot)
    return snapshots


def build_playback_html(video_bytes: bytes, filename: str, snapshots: list[dict[str, Any]]) -> str:
    mime = mimetypes.guess_type(filename)[0] or 'video/mp4'
    if not mime.startswith('video/'):
        mime = 'video/mp4'
    payload = json.dumps(snapshots, ensure_ascii=False).replace('<', '\\u003c')
    source = base64.b64encode(video_bytes).decode('ascii')
    return _TEMPLATE.replace('__MIME__', mime).replace('__VIDEO__', source).replace('__SNAPSHOTS__', payload)


_TEMPLATE = '''<!doctype html><html lang="vi"><meta charset="utf-8">
<style>
body{font:15px system-ui,sans-serif;margin:0;color:#172033;background:#fff}
.layout{display:grid;grid-template-columns:minmax(0,1.2fr) minmax(290px,1fr);gap:20px}
video{width:100%;max-height:440px;background:#111;border-radius:10px}
h3{margin:0 0 12px}.step{padding:9px 12px;margin:6px 0;border:1px solid #ddd;border-radius:8px}
small{display:block;color:#596579;margin-top:4px}.active{background:#eaf3ff;border-color:#3985dc}
.done{background:#edf9f0}.warn{background:#fff5e6}#clock{margin:10px 0;font-weight:600}
#alerts{max-height:130px;overflow:auto;padding:10px;background:#f5f7fa;border-radius:8px}
@media(max-width:650px){.layout{grid-template-columns:1fr}video{max-height:260px}}
</style><div class="layout"><section>
<video id="video" controls playsinline preload="metadata" src="data:__MIME__;base64,__VIDEO__"></video>
<div id="clock"></div><div id="action"></div>
<p><small>Kết quả đã phân tích trước. Checklist và cảnh báo cập nhật theo thời điểm phát video.</small></p>
<h3>Cảnh báo đến thời điểm đang xem</h3><div id="alerts" role="status"></div>
</section><section><h3>Xác nhận 6 bước SOP</h3><div id="steps" aria-live="polite"></div></section></div>
<script>
const snapshots=__SNAPSHOTS__;
const video=document.getElementById('video');
const badges={'Đã hoàn thành':'✅','Đang thực hiện':'🔵','Bỏ qua':'🔴','Sai thứ tự':'🟠','Không đủ quan sát':'🟡','Chưa thực hiện':'⚪'};
const waiting={
 steps:(snapshots[0]?.steps ?? []).map(({step_id,step_name,action})=>({
  step_id,step_name,action,status:'Chưa thực hiện',detail:'Chưa tới bước này.'
 })),
 action:null,alerts:[]
};
let previous=null;
function update(){
 const t=video.currentTime;
 document.getElementById('clock').textContent='Thời điểm: '+t.toFixed(1)+' giây';
 let lo=0,hi=snapshots.length-1,index=-1;
 if(t>0 || !video.paused){
  while(lo<=hi){const mid=(lo+hi)>>1;if(snapshots[mid].time<=t){index=mid;lo=mid+1}else hi=mid-1}
 }
 if(index===previous)return;previous=index;
 const state=snapshots[index] ?? waiting;
 const steps=document.getElementById('steps');steps.replaceChildren();
 for(const item of state.steps){
  const row=document.createElement('div');row.className='step '+(item.status==='Đang thực hiện'?'active':item.status==='Đã hoàn thành'?'done':['Bỏ qua','Sai thứ tự','Không đủ quan sát'].includes(item.status)?'warn':'');
  const title=document.createElement('strong');title.textContent=badges[item.status]+' '+item.step_id+' · '+item.step_name;
  const status=document.createElement('div');status.textContent=item.status;
  const detail=document.createElement('small');detail.textContent=item.detail;
  row.append(title,status,detail);steps.append(row);
 }
 const active=state.steps.find(s=>s.action===state.action);
 const action=document.getElementById('action');
 if(state===waiting)action.textContent='Bấm phát hoặc tua video để xem nhận diện.';
 else action.textContent=state.action?'Nhận diện: '+(active?active.step_name:state.action)+(state.confidence==null?'':' · Độ tin cậy: '+(state.confidence*100).toFixed(1)+'%'):'Chưa có hành động tại thời điểm này.';
 const alerts=document.getElementById('alerts');alerts.replaceChildren();
 if(!state.alerts.length)alerts.textContent='Chưa có cảnh báo tại thời điểm này.';
 for(const alert of state.alerts){const line=document.createElement('div');line.textContent='⚠ '+alert.time.toFixed(1)+'s · '+alert.label+' ('+alert.observation+')';alerts.append(line)}
}
for(const event of ['timeupdate','seeking','seeked','loadedmetadata','play','pause','ended'])video.addEventListener(event,update);
update();
</script></html>'''
