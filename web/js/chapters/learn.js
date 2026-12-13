import { QUESTIONS } from '../questions.js';
import { collection } from '../explainer.js';

export default collection({
  base: 'learn', name: 'Questions', items: QUESTIONS,
  hubTitle: 'Questions',
  hubLede: 'Plain questions about language models, each answered with something you can run.',
  extra: [
    ['#/tools/llm-training-cost-calculator', 'How much does it cost to train an LLM?', 'Compute is about 6 × parameters × tokens. Set both, and your price per GPU-hour, to get an estimate.', 'on its tool page'],
    ['#/tools/sampling-playground', 'What does temperature actually do?', 'It reshapes the model\'s next-token probabilities. Drag it on a real model and watch.', 'on its tool page'],
  ],
});
