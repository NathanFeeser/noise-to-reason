// Glossary terms that have a full page of their own, and its address: /glossary/<slug>.
// Kept apart from terms.js (the pages' content) so glossary.js can link to them without a circular import.
// A term can also point at a tool page that already explains it.
export const TERM_SLUG = {
  grpo: 'grpo', rlvr: 'rlvr', reward_hacking: 'reward-hacking', muon: 'muon-optimizer', kv_cache: 'kv-cache',
  gqa: 'grouped-query-attention', rope: 'rotary-position-embedding', rmsnorm: 'rmsnorm', swiglu: 'swiglu',
  mla: 'multi-head-latent-attention', logit_lens: 'logit-lens', moe: 'mixture-of-experts', chat_template: 'chat-template',
};
export const TERM_TOOL = { specdec: 'speculative-decoding-calculator' };
/** Where a term's link goes: its own page, a tool page, or its entry in the glossary list. */
export const termPath = (key) => TERM_SLUG[key] ? `glossary/${TERM_SLUG[key]}` : TERM_TOOL[key] ? `tools/${TERM_TOOL[key]}` : `glossary/${key}`;
