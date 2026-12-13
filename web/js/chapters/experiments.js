import { EXPERIMENTS } from '../experiments.js';
import { collection } from '../explainer.js';

export default collection({
  base: 'experiments', name: 'Experiments', items: EXPERIMENTS,
  hubTitle: 'Experiments',
  hubLede: 'Things we ran on this guide\'s own model, with the results. Every number comes from the run itself, and each experiment can be repeated on a laptop.',
  extra: [
    ['#/glossary/reward-hacking', 'A model that learned to cheat in 200 steps', 'Rewarded only for the final number of a sum, a small model learned to write correct totals beside wrong equations. The curves and the sampled answers.', 'on its glossary page'],
    ['#/compare/adamw-vs-muon', 'Muon vs AdamW on the same model', 'The same model pretrained twice, once with each optimizer setup, and both loss curves.', 'on its comparison page'],
  ],
});
