import { COMPARES } from '../compare.js';
import { collection } from '../explainer.js';

export default collection({
  base: 'compare', name: 'Comparisons', items: COMPARES,
  hubTitle: 'Comparisons',
  hubLede: 'Terms that get confused, side by side. Each page has a table, the reasoning behind it, and a live demo or a measured result from this guide\'s own model.',
  extra: [
    ['#/tools/sampling-playground', 'Temperature vs top-k vs top-p vs min-p', 'Drag all four on a real model\'s next-token distribution and see what each one changes.', 'on its tool page'],
    ['#/glossary/rmsnorm', 'RMSNorm vs LayerNorm vs BatchNorm', 'What each normalization does, where it is used, and the four lines of code for the one modern language models use.', 'on its glossary page'],
  ],
});
