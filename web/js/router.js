// Navigation without a page load. Pages have real addresses (/attention), so they can be linked, shared and
// indexed; inside the app a click just swaps the chapter. main.js supplies the function that draws a page.
import { toPath } from './pages.js';

let draw = () => {};
export function onRoute(fn) { draw = fn; }

/** Go to a page: navigate('attention'), navigate('/glossary/kv_cache') or an old-style '#/attention'. */
export function navigate(to) {
  const path = toPath(to);
  if (path !== location.pathname) history.pushState(null, '', path);
  draw();
}
