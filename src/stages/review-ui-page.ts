/** Localhost review page. Served only on 127.0.0.1. */

export const REVIEW_UI_PAGE = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>redub review</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { color-scheme: dark; --bg:#12141a; --fg:#e8e6e1; --muted:#9aa3b2; --line:#2a3140; --sel:#2c4a6e; --accent:#7eb8ff; --warn:#e6c07b; }
  * { box-sizing: border-box; }
  body { margin: 0; font: 14px/1.4 Segoe UI, sans-serif; background: var(--bg); color: var(--fg); }
  header { position: sticky; top: 0; z-index: 2; background: #0d0f14; border-bottom: 1px solid var(--line); padding: 8px 12px; }
  .top { display: flex; gap: 16px; align-items: flex-start; flex-wrap: wrap; }
  video { width: 480px; max-width: 100%; background: #000; }
  .panel { flex: 1; min-width: 280px; }
  .help { color: var(--muted); font-size: 12px; margin-top: 8px; }
  .row-list { border-collapse: collapse; width: 100%; }
  .row-list td, .row-list th { border-bottom: 1px solid var(--line); padding: 6px 8px; vertical-align: top; text-align: left; }
  tr.sel { background: var(--sel); }
  .id { font-variant-numeric: tabular-nums; white-space: nowrap; }
  .times { font-variant-numeric: tabular-nums; color: var(--muted); white-space: nowrap; }
  .badge { display: inline-block; font-size: 11px; padding: 0 6px; border: 1px solid var(--line); border-radius: 8px; color: var(--muted); margin-right: 4px; }
  .badge.words { color: var(--accent); border-color: var(--accent); }
  .parent { color: var(--muted); font-size: 12px; margin-top: 4px; }
  .ecapa { color: var(--muted); font-size: 11px; }
  .flag { color: var(--warn); font-size: 12px; }
  button, select, input { font: inherit; }
  button { background: #243044; color: var(--fg); border: 1px solid #3a4a63; padding: 4px 10px; cursor: pointer; }
  button:hover { background: #2e3d55; }
  input[type=text] { background: #1a2030; color: var(--fg); border: 1px solid #3a4a63; padding: 4px 8px; width: 140px; }
  .status { min-height: 1.4em; color: var(--accent); }
  .err { color: #f0a0a0; }
</style>
</head>
<body>
<header>
  <div class="top">
    <video id="video" controls preload="metadata"></video>
    <audio id="audio" preload="metadata"></audio>
    <div class="panel">
      <div id="title"></div>
      <div>
        <button type="button" id="btn-stem">Play stem</button>
        <button type="button" id="btn-mix">Play mix + video</button>
        <button type="button" id="btn-split">Split at playhead</button>
        <button type="button" id="btn-save">Save CSV</button>
      </div>
      <div>
        Speaker
        <select id="speaker-select"></select>
        <input type="text" id="speaker-new" placeholder="new voice-group name" autocomplete="off">
        <button type="button" id="btn-add-name">Add name</button>
      </div>
      <div class="status" id="status"></div>
      <div class="help">
        j/k or arrows: next/prev. Space: play stem. v: play mix+video. 1-9: assign speaker. x: split at playhead. Ctrl+S: save CSV.
        import-review is a separate step. Voice groups are pyannote labels (one studio actor may cover several characters), not characters.
      </div>
    </div>
  </div>
</header>
<table class="row-list">
  <thead>
    <tr>
      <th>id</th>
      <th>start–end</th>
      <th>speaker</th>
      <th>text</th>
      <th></th>
    </tr>
  </thead>
  <tbody id="tbody"></tbody>
</table>
<script>
const MIX_PAD = 0.5;
let data = { rows: [], speakers: [], words: {}, name: '' };
let selected = 0;
let mode = null;
const video = document.getElementById('video');
const audio = document.getElementById('audio');
const tbody = document.getElementById('tbody');
const speakerSelect = document.getElementById('speaker-select');
const speakerNew = document.getElementById('speaker-new');
const statusEl = document.getElementById('status');

function setStatus(msg, err) {
  statusEl.textContent = msg || '';
  statusEl.className = 'status' + (err ? ' err' : '');
}
function row() { return data.rows[selected]; }
function isTypingTarget(el) {
  if (!el) return false;
  const tag = el.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || el.isContentEditable;
}
function fmt(t) { return Number(t).toFixed(3); }
function refreshSpeakers() {
  const set = new Set(data.speakers.concat(data.rows.map(r => r.speaker).filter(Boolean)));
  const py = [...set].filter(s => /^SPEAKER_\\d+$/.test(s)).sort((a,b) => a.localeCompare(b, undefined, { numeric: true }));
  const rest = [...set].filter(s => !/^SPEAKER_\\d+$/.test(s)).sort();
  data.speakers = [...py, ...rest];
  const cur = row() && row().speaker;
  speakerSelect.innerHTML = data.speakers.map(s => '<option value="'+s.replace(/"/g,'&quot;')+'">'+s+'</option>').join('');
  if (cur) speakerSelect.value = cur;
}
function render() {
  refreshSpeakers();
  tbody.innerHTML = data.rows.map((r, i) => {
    const split = r.split && r.text_parent && r.text_parent !== r.text_original;
    const words = r.text_source === 'filetrans-words';
    return '<tr data-i="'+i+'" class="'+(i===selected?'sel':'')+'">'
      + '<td class="id">'+r.id+'</td>'
      + '<td class="times">'+fmt(r.start)+' – '+fmt(r.end)+'</td>'
      + '<td>'+r.speaker+'<div class="ecapa">'+(r.ecapa_cluster ? 'ECAPA '+r.ecapa_cluster : '')+'</div></td>'
      + '<td>'
      + (words ? '<span class="badge words">filetrans word timestamps</span>' : '<span class="badge">'+r.text_source+'</span>')
      + (r.split ? '<span class="badge">split</span>' : '')
      + (r.flag ? '<div class="flag">'+r.flag+'</div>' : '')
      + '<div>'+escapeHtml(r.text_original)+'</div>'
      + (split || (r.split && r.text_parent) ? '<div class="parent">parent: '+escapeHtml(r.text_parent)+'</div>' : '')
      + '</td>'
      + '<td><button type="button" data-act="stem" data-i="'+i+'">stem</button> '
      + '<button type="button" data-act="mix" data-i="'+i+'">mix</button></td>'
      + '</tr>';
  }).join('');
  const sel = tbody.querySelector('tr.sel');
  if (sel) sel.scrollIntoView({ block: 'nearest' });
  document.getElementById('title').textContent = data.name + '  row ' + (row() ? row().id : '') + '  (' + (selected+1) + '/' + data.rows.length + ')';
}
function escapeHtml(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function select(i) {
  if (i < 0 || i >= data.rows.length) return;
  selected = i;
  render();
}
function stopAll() {
  audio.pause();
  video.pause();
  mode = null;
}
function playStem(i) {
  if (i != null) select(i);
  const r = row();
  if (!r) return;
  stopAll();
  mode = 'stem';
  const go = () => { audio.currentTime = r.start; audio.play(); };
  if (audio.readyState >= 1) go(); else audio.addEventListener('loadedmetadata', go, { once: true });
  setStatus('stem '+r.id+' '+fmt(r.start)+'–'+fmt(r.end));
}
function playMix(i) {
  if (i != null) select(i);
  const r = row();
  if (!r) return;
  stopAll();
  mode = 'mix';
  const start = Math.max(0, r.start - MIX_PAD);
  const go = () => { video.currentTime = start; video.play(); };
  if (video.readyState >= 1) go(); else video.addEventListener('loadedmetadata', go, { once: true });
  setStatus('mix+video '+r.id+' '+fmt(start)+'–'+fmt(r.end + MIX_PAD)+' (0.5s pad)');
}
audio.addEventListener('timeupdate', () => {
  const r = row();
  if (mode === 'stem' && r && audio.currentTime >= r.end) { audio.pause(); mode = null; }
});
video.addEventListener('timeupdate', () => {
  const r = row();
  if (mode === 'mix' && r && video.currentTime >= r.end + MIX_PAD) { video.pause(); mode = null; }
});
function playheadTime() {
  if (mode === 'mix' && !video.paused) return video.currentTime;
  if (mode === 'stem' && !audio.paused) return audio.currentTime;
  if (mode === 'mix') return video.currentTime;
  if (mode === 'stem') return audio.currentTime;
  return null;
}
async function splitHere() {
  const r = row();
  const t = playheadTime();
  if (t == null) { setStatus('Play the line first, then split at the playhead.', true); return; }
  const res = await fetch('/api/split', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ id: r.id, time: t, rows: data.rows }),
  });
  const body = await res.json();
  if (!res.ok) { setStatus(body.error || 'split failed', true); return; }
  data.rows = body.rows;
  selected = data.rows.findIndex(x => x.start <= t && t < x.end);
  if (selected < 0) selected = 0;
  render();
  setStatus('split '+r.id+' at '+fmt(t));
}
function assignSpeaker(name) {
  const r = row();
  if (!r || !name) return;
  r.speaker = name;
  if (!data.speakers.includes(name)) data.speakers.push(name);
  render();
  setStatus(r.id+' -> '+name);
}
async function saveCsv() {
  const res = await fetch('/api/save', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ rows: data.rows }),
  });
  const body = await res.json();
  if (!res.ok) { setStatus(body.error || 'save failed', true); return; }
  setStatus('wrote '+body.path+' ('+body.rows+' rows). import-review is a separate step.');
}
document.getElementById('btn-stem').onclick = () => playStem();
document.getElementById('btn-mix').onclick = () => playMix();
document.getElementById('btn-split').onclick = () => splitHere();
document.getElementById('btn-save').onclick = () => saveCsv();
document.getElementById('btn-add-name').onclick = () => {
  const name = speakerNew.value.trim();
  if (!name) return;
  assignSpeaker(name);
  speakerNew.value = '';
};
speakerSelect.onchange = () => assignSpeaker(speakerSelect.value);
tbody.addEventListener('click', (ev) => {
  const tr = ev.target.closest('tr');
  if (!tr) return;
  const i = Number(tr.dataset.i);
  const act = ev.target.dataset && ev.target.dataset.act;
  if (act === 'stem') playStem(i);
  else if (act === 'mix') playMix(i);
  else select(i);
});
document.addEventListener('keydown', (ev) => {
  if (isTypingTarget(ev.target)) {
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 's') { ev.preventDefault(); saveCsv(); }
    return;
  }
  if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 's') { ev.preventDefault(); saveCsv(); return; }
  if (ev.key === 'j' || ev.key === 'ArrowDown') { ev.preventDefault(); select(selected + 1); }
  else if (ev.key === 'k' || ev.key === 'ArrowUp') { ev.preventDefault(); select(selected - 1); }
  else if (ev.key === ' ' ) { ev.preventDefault(); playStem(); }
  else if (ev.key === 'v') { ev.preventDefault(); playMix(); }
  else if (ev.key === 'x') { ev.preventDefault(); splitHere(); }
  else if (/^[1-9]$/.test(ev.key)) {
    ev.preventDefault();
    const name = data.speakers[Number(ev.key) - 1];
    if (name) assignSpeaker(name);
  }
});
async function boot() {
  const res = await fetch('/api/project');
  data = await res.json();
  audio.src = '/media/dialogue';
  video.src = '/media/video';
  render();
  setStatus('localhost only. Save writes segments.review.csv; does not import-review.');
}
boot();
</script>
</body>
</html>
`;
