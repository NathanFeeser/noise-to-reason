import { T } from '../glossary.js';
import { html, h, callout, widget, lineChart, smooth, esc, onDispose } from '../ui.js';
import { post, setRun, state, refreshStatus } from '../api.js';

export default {
  async render(root) {
    root.innerHTML = html`
<div class="kicker">Workbench</div>
<h1>Training Lab</h1>
<p class="lede">Run the whole pipeline yourself, live: build the corpus, train the ${T('tokenizer')}, ${T('pretraining')}, ${T('sft')}, then ${T('grpo')}.
Change the knobs and see what breaks.</p>
<div class="prose">
<p>Runs are saved under <code>runs/&lt;name&gt;/</code>. The guide reads from the run chosen in the sidebar (default: <code>default</code>), so training a new run named
<code>live</code> won't disturb the chapters until you switch to it. The full default pipeline takes about 5–6 minutes on an Apple-silicon laptop: pretraining uses the ${T('gpu')} (${T('mps')})
if available, and SFT and ${T('rl')} run on the ${T('cpu')}.</p>
</div>
<div id="w-ctl"></div>
<div id="w-live"></div>
${callout('tip', 'Experiments worth trying', `<ul style="margin:4px 0">
<li><b>Turn off ${T('muon')}</b> (${T('adamw')} only) and compare the pretraining curves. The <a href="#/pretrain">Pretraining</a> chapter plots whichever run is selected.</li>
<li><b>Shrink the model</b> to width 64 and 2 layers. Does it still learn arithmetic?</li>
<li><b>Pretrain for only 300 steps</b>, then SFT. Can fine-tuning rescue a weak base model? (Mostly no: SFT surfaces knowledge, it doesn't create it.)</li>
<li><b>RL group size 2</b> vs 16. Watch the "zero advantage" fraction in the <a href="#/rl">RL chapter</a>.</li>
<li><b>Add a ${T('kl')} penalty</b> (β = 0.1). Accuracy rises more slowly, but the model stays closer to the SFT model.</li></ul>`)}
`;
    if (state.status?.public) {
      const src = state.status.source_url;
      root.querySelector('#w-ctl').append(h(callout('tip', 'Training is turned off in this hosted copy', `
        <p style="margin:4px 0">This copy of the guide runs on one small shared server, so it serves the already-trained model read-only.
        Every chapter still runs that model live; only the full training runs below need your own computer.</p>
        <p style="margin:4px 0">To train your own: ${src ? `download the code from <a href="${esc(src)}" target="_blank" rel="noopener">this guide's repository</a>` : 'download the code for this guide'},
        then run <code>pip install -r requirements.txt</code> and <code>python -m llm.server</code>, and open this page on your own machine.</p>`)));
      root.querySelector('#w-live').remove();
      return;
    }
    const w = widget('Configure a run');
    root.querySelector('#w-ctl').append(w.el);
    const f = h(`<div class="grid3">
      <label class="ctl" style="flex-direction:column;align-items:flex-start">run name<input type="text" name="run" value="live" style="min-width:0;width:100%"></label>
      <div class="col" style="font-size:13.5px;color:var(--muted)">stages
        <label class="ctl"><input type="checkbox" name="s_pretrain" checked> data + tokenizer + pretrain</label>
        <label class="ctl"><input type="checkbox" name="s_sft" checked> SFT</label>
        <label class="ctl"><input type="checkbox" name="s_rl" checked> RL (GRPO)</label></div>
      <div class="col" style="font-size:13.5px;color:var(--muted)">model
        <label class="ctl">width d_model <select name="d_model"><option>64</option><option selected>128</option><option>192</option></select></label>
        <label class="ctl">layers <select name="n_layer"><option>2</option><option selected>4</option><option>6</option></select></label>
        <label class="ctl"><input type="checkbox" name="use_muon" checked> Muon for matrices (else AdamW only)</label></div>
      <label class="ctl" style="flex-direction:column;align-items:flex-start">pretrain steps<input type="text" name="pretrain_steps" value="2500" style="min-width:0;width:100%"></label>
      <label class="ctl" style="flex-direction:column;align-items:flex-start">SFT steps<input type="text" name="sft_steps" value="600" style="min-width:0;width:100%"></label>
      <div class="col" style="font-size:13.5px;color:var(--muted)">RL
        <label class="ctl">steps <input type="text" name="rl_steps" value="200" style="min-width:0;width:80px"></label>
        <label class="ctl">group size G <select name="group"><option>2</option><option>4</option><option selected>8</option><option>16</option></select></label>
        <label class="ctl">learning rate <input type="text" name="rl_lr" value="0.0002" style="min-width:0;width:90px"></label>
        <label class="ctl">KL β <input type="text" name="beta_kl" value="0" style="min-width:0;width:60px"></label></div>
    </div>`);
    const start = h(`<button class="primary">Train</button>`), stop = h(`<button>Stop</button>`), status = h(`<span style="color:var(--muted);font-size:13.5px"></span>`);
    const row = h(`<div class="row" style="margin-top:14px"></div>`); row.append(start, stop, status);
    w.body.append(f, row);
    const val = (n) => f.querySelector(`[name=${n}]`);
    start.onclick = async () => {
      const stages = ['pretrain', 'sft', 'rl'].filter(s => val('s_' + s).checked);
      const options = {
        pretrain_steps: +val('pretrain_steps').value, sft_steps: +val('sft_steps').value, rl_steps: +val('rl_steps').value,
        group: +val('group').value, rl_lr: +val('rl_lr').value, beta_kl: +val('beta_kl').value, use_muon: val('use_muon').checked,
        model: { d_model: +val('d_model').value, n_layer: +val('n_layer').value },
      };
      try {
        await post('/api/train', { run: val('run').value.replace(/[^\w-]/g, '') || 'live', stages, options });
        since = 0; events = []; poll();
      } catch (e) { status.textContent = e.message; }
    };
    stop.onclick = () => post('/api/train/stop');

    // ---------------------------------------------------------------- live view
    const wl = widget('Live', 'Charts update as training runs (lines are smoothed). Checkpoint samples appear in the log.');
    root.querySelector('#w-live').append(wl.el);
    const charts = h(`<div class="grid3"></div>`), log = h(`<div style="margin-top:12px;max-height:420px;overflow:auto;font-family:var(--mono);font-size:12.5px"></div>`);
    wl.body.append(charts, log);
    let since = 0, events = [], timer = null, alive = true;
    onDispose(() => { alive = false; clearTimeout(timer); });
    const P = { s: [], l: [] }, S = { s: [], l: [] }, R = { s: [], r: [], acc: [], accS: [] };
    function drawCharts() {
      charts.innerHTML = '';
      const c1 = h(`<div><div style="font-size:12.5px;color:var(--muted)">pretraining loss</div></div>`), c2 = h(`<div><div style="font-size:12.5px;color:var(--muted)">SFT loss (assistant tokens only)</div></div>`), c3 = h(`<div><div style="font-size:12.5px;color:var(--muted)">GRPO: <span style="color:#ffd08a">mean reward of sampled answers</span> · <span style="color:#4ade80">greedy accuracy on the eval set</span></div></div>`);
      if (P.s.length > 1) c1.append(lineChart({ height: 180, xlabel: 'step', ylabel: 'loss (nats)', series: [{ name: 'train loss', x: P.s, y: smooth(P.l, 0.9), color: '#5cc8ff' }], ymin: 0 }));
      if (S.s.length > 1) c2.append(lineChart({ height: 180, xlabel: 'step', ylabel: 'loss (nats)', series: [{ name: 'SFT loss', x: S.s, y: smooth(S.l, 0.8), color: '#c9b8ff' }], ymin: 0 }));
      if (R.s.length > 1) c3.append(lineChart({ height: 180, xlabel: 'step', ylabel: 'fraction correct', ymin: 0, ymax: 1, series: [{ name: 'reward (sampled)', x: R.s, y: smooth(R.r, 0.85), color: '#ffd08a' }, { name: 'eval accuracy (greedy)', x: R.accS, y: R.acc, color: '#4ade80', dots: true }] }));
      charts.append(c1, c2, c3);
    }
    function handle(ev) {
      if (ev.type === 'pretrain_step') { P.s.push(ev.step); P.l.push(ev.loss); status.textContent = `pretraining step ${ev.step} · loss ${ev.loss.toFixed(3)} · ${Math.round(ev.tok_per_s).toLocaleString()} tok/s`; return; }
      if (ev.type === 'sft_step') { S.s.push(ev.step); S.l.push(ev.loss); status.textContent = `SFT step ${ev.step} · loss ${ev.loss.toFixed(3)}`; return; }
      if (ev.type === 'rl_step') { R.s.push(ev.step); R.r.push(ev.reward); if (ev.eval_acc !== undefined) { R.accS.push(ev.step); R.acc.push(ev.eval_acc); } status.textContent = `GRPO step ${ev.step} · reward ${ev.reward.toFixed(2)}`; return; }
      if (ev.type === 'log' && ev.msg.startsWith('merge')) return;
      let line = '';
      if (ev.type === 'checkpoint') {
        line = `<b style="color:var(--accent)">✓ checkpoint ${esc(ev.id)}</b>${ev.val_loss !== undefined ? ` val ${ev.val_loss.toFixed(3)}` : ''}${ev.arith3_acc !== undefined ? ` · 3-term acc ${(100 * ev.arith3_acc).toFixed(0)}%` : ''}`;
        if (ev.samples) line += ev.samples.slice(0, 3).map(s => `<div style="color:var(--muted);padding-left:16px">${esc(s.prompt)} <span style="color:var(--text)">${esc(s.completion.slice(0, 100))}</span></div>`).join('');
      } else if (ev.type === 'stage') line = `<b style="color:var(--pos)">▸ ${esc(ev.stage)}</b> ${esc(ev.msg || '')}`;
      else if (ev.type === 'done') line = `<b style="color:var(--good)">■ done${ev.stopped ? ' (stopped)' : ''}</b>. Select this run in the sidebar to explore it in every chapter.`;
      else if (ev.type === 'error') line = `<span class="err">${esc(ev.msg)}\n${esc(ev.tb || '')}</span>`;
      else line = esc(ev.msg || JSON.stringify(ev));
      log.prepend(h(`<div style="padding:4px 0;border-bottom:1px solid var(--line)">${line}</div>`));
    }
    async function poll() {
      clearTimeout(timer);
      if (!alive) return;
      const r = await fetch(`/api/train/events?since=${since}`).then(x => x.json());
      since = r.next;
      r.events.forEach(handle);
      if (r.events.length) drawCharts();
      start.disabled = r.running; stop.disabled = !r.running;
      if (r.running) timer = setTimeout(poll, 800);
      else if (r.events.some(e => e.type === 'done')) { await refreshStatus(); }
    }
    poll();
  },
};
