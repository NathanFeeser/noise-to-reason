// Thin client for the local Python server (llm/server.py).
export const state = { run: localStorage.getItem('atlas.run') || 'default', status: null };

export function setRun(r) { state.run = r; localStorage.setItem('atlas.run', r); }

async function req(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = res.statusText;
    try { const j = await res.json(); msg = j.detail || JSON.stringify(j); } catch {}
    throw new Error(msg);
  }
  return res.json();
}
export const get = (path, params = {}) => {
  const q = new URLSearchParams({ run: state.run, ...params });
  return req(`${path}?${q}`);
};
export const post = (path, body = {}) =>
  req(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ run: state.run, ...body }) });

export async function refreshStatus() {
  try { state.status = await get('/api/status'); }
  catch (e) {
    // a run remembered from an earlier visit may not exist here (or on the hosted copy): fall back to "default"
    if (state.run !== 'default') { setRun('default'); return refreshStatus(); }
    state.status = { error: e.message, checkpoints: [] };
  }
  return state.status;
}

export const checkpoints = (stage) => (state.status?.checkpoints || []).filter(c => !stage || c.stage === stage);
export const latest = (stage) => { const c = checkpoints(stage); return c.length ? c[c.length - 1].id : null; };
export const hasModel = () => checkpoints().length > 0;
