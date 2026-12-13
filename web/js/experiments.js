// Experiment write-ups (/experiments/<slug>): something we ran on the guide's own model, with the result.
// Same fields as web/js/tools.js. Every number and every sample is read from data/run.js (generated from
// the shipped run), so the write-up cannot drift from the model.
import { T } from './glossary.js';
import { html, h, esc, src, lineChart, widget } from './ui.js';
import { get } from './api.js';
import { RUN } from './data/run.js';

const last = (a) => a[a.length - 1];
const P = RUN.pretrain.ckpts;
/** Model output as it came, with unprintable bytes shown as a dot so the table stays readable. */
const show = (s, n = 70) => esc(s.slice(0, n)).replace(/[\u0000-\u001f�]/g, '·');
const sampleRows = (i) => P.map(c => `<tr><td class="num">${c.step.toLocaleString()}</td><td class="num">${c.val_loss.toFixed(2)}</td><td class="mono" style="font-size:12.5px">${show(c.samples[i].completion)}</td></tr>`).join('');
const sampleTable = (i) => `<table class="t"><tr><th>step</th><th>validation loss</th><th>the model continues “${esc(P[0].samples[i].prompt)}” with…</th></tr>${sampleRows(i)}</table>`;

async function lossChart(el) {
  const hist = (await get('/api/history')).pretrain;
  const w = widget('Loss over training, on a log-scale step axis', 'Most of the learning happens in the first few percent of the steps. Dots are validation loss at the saved checkpoints.');
  el.append(w.el);
  w.body.append(lineChart({ height: 240, logx: true, xlabel: 'step + 1 (log scale)', ylabel: 'cross-entropy (nats)', ymin: 0, series: [
    { name: 'training loss', x: hist.step.map(s => s + 1), y: hist.loss, color: '#5cc8ff', opacity: 0.35, width: 1 },
    { name: 'validation loss', x: hist.val_step.map(s => s + 1), y: hist.val, color: '#ff9f43', dots: true, width: 2 },
  ], hlines: [{ y: Math.log(RUN.corpus.vocab_size), label: `uniform guess: ln ${RUN.corpus.vocab_size}`, color: '#93a0b6', dash: '2 5' }] }));
}

export const EXPERIMENTS = [
  {
    slug: 'what-a-model-learns-first', chapter: 'pretrain', model: true, slots: 2,
    title: 'What a language model learns first',
    seo: 'What does a language model learn first? 2,500 training steps, checkpoint by checkpoint',
    desc: 'We saved a small language model at 13 points during training and asked each version the same questions. The order in which abilities appear (word frequencies, grammar, facts, then arithmetic) is shown here in the model\'s own words.',
    lede: `We trained a small language model from random noise for ${RUN.pretrain.steps.toLocaleString()} steps, saved it at ${P.length} points along the way, and gave every saved version the same prompts. <b>Easy statistics appear first and real computation last.</b> Here is the whole sequence, in the model's own output.`,
    mount: async (a, b) => { (await import('./chapters/pretrain.js')).timeTravelWidget(a); await lossChart(b); },
    body: () => html`
<h2>The setup</h2>
<ul>
<li><b>Model:</b> a ${RUN.config.n_layer}-layer transformer with about 800,000 ${T('param', 'parameters')}.</li>
<li><b>Data:</b> ${RUN.corpus.docs.toLocaleString()} generated documents: short stories, facts ("A cow says moo.") and sums ("23 + 45 = 68.").</li>
<li><b>Training:</b> ${T('pretraining')} only. The one objective is to predict the next ${T('token')}.</li>
<li><b>Sampling:</b> ${T('temperature')} 0.8 with a fixed random seed, so differences between rows come from the weights alone.</li>
</ul>
<p>Validation ${T('loss')} starts at ${P[0].val_loss.toFixed(2)}, the value for a pure guess among ${RUN.corpus.vocab_size} tokens, and ends at ${last(P).val_loss.toFixed(2)}.</p>
<h2>A fact: "A cow says…"</h2>
${sampleTable(1)}
<h2>A sum: "23 + 45 =…"</h2>
<p>The right answer is 68.</p>
${sampleTable(3)}
<h2>What the tables show</h2>
<table class="t">
<tr><th>steps</th><th>what appears</th></tr>
<tr><td class="mono">0</td><td>Nothing. Random tokens, including broken bytes.</td></tr>
<tr><td class="mono">~10–25</td><td><b>Token frequencies.</b> Common words and digits become likely, in no sensible order.</td></tr>
<tr><td class="mono">~40–60</td><td><b>Local grammar.</b> Phrases and sentence shapes appear, but the content is wrong: the cow doesn't say moo yet, and sums are followed by arbitrary numbers.</td></tr>
<tr><td class="mono">~100–300</td><td><b>Facts.</b> "moo" arrives and stays. Sentences that follow are true statements from the training world.</td></tr>
<tr><td class="mono">~800–2,500</td><td><b>Arithmetic.</b> The sum is still wrong long after the facts are right, and comes out correct only near the end.</td></tr>
</table>
<p>The fact is settled within a few hundred steps. The sum takes most of the run. Recalling "cow → moo" is a lookup; adding two numbers has to be computed, digit by digit with carries, and that takes far longer to learn.</p>
<h2>Why this order</h2>
<p>Training always moves the weights in whatever direction lowers the loss fastest. Early on, the biggest saving is simply knowing which tokens are common. Then word order. Then which facts go together. Arithmetic lowers the loss on only a fraction of the text and needs a real procedure, so it comes last.</p>
<p>Large models show the same broad pattern over trillions of tokens.</p>
<h2>Check it yourself</h2>
<p>The first box above shows all four prompts at every checkpoint. The exact steps vary from run to run; the order does not usually change.</p>
${src('llm/pipeline.py', 'Run.pretrain', { note: 'The training run, including where the checkpoints are saved.' })}
${src('llm/pipeline.py', 'Run.pretrain_samples', { note: 'How the samples in the tables were generated.' })}`,
    faq: () => [
      ['What does a language model learn first?', 'Token frequencies: which pieces of text are common at all. After that come local word order and grammar, then facts and consistent content, and last anything that needs actual computation, such as arithmetic.'],
      ['Why is arithmetic learned so late?', 'A fact can be recalled, but a sum has to be computed, with carries, for numbers the model may never have seen together. That procedure takes many more training steps to form than a simple association.'],
      ['Does the same thing happen in large models?', 'The broad pattern, simple statistics first and harder computation later, is seen in large models too, spread over trillions of tokens rather than a few million.'],
    ],
  },
];
