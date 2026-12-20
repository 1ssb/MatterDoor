'use strict';
document.documentElement.classList.add('js');
const buttons = [...document.querySelectorAll('.plot-tab')];
const panels = [...document.querySelectorAll('.plot-panel')];
function selectPlot(button) {
  for (const item of buttons) {
    const active = item === button;
    item.classList.toggle('active', active);
    item.setAttribute('aria-pressed', String(active));
  }
  for (const panel of panels) panel.hidden = panel.dataset.plot !== button.dataset.panel;
}
for (const button of buttons) {
  button.addEventListener('click', () => selectPlot(button));
  button.addEventListener('keydown', event => {
    const offset = {ArrowRight:1, ArrowDown:1, ArrowLeft:-1, ArrowUp:-1}[event.key];
    if (!offset) return;
    event.preventDefault();
    const next = buttons[(buttons.indexOf(button) + offset + buttons.length) % buttons.length];
    selectPlot(next); next.focus();
  });
}
if (buttons.length) selectPlot(buttons[0]);
const copyButton = document.querySelector('.copy-citation');
copyButton?.addEventListener('click', async () => {
  const text = document.querySelector('#bibtex').textContent;
  const status = document.querySelector('.copy-status');
  try {
    await navigator.clipboard.writeText(text + '\n');
    copyButton.textContent = 'Copied'; status.textContent = 'MatterDoor citation copied.';
    setTimeout(() => { copyButton.textContent = 'Copy citation'; }, 2200);
  } catch {
    const selection = window.getSelection(); const range = document.createRange();
    range.selectNodeContents(document.querySelector('#bibtex'));
    selection.removeAllRanges(); selection.addRange(range);
    status.textContent = 'Citation selected. Copy using your browser or keyboard.';
  }
});
if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
  for (const video of document.querySelectorAll('video')) video.pause();
}

const demoVideo = document.querySelector('#presentation-demo');
for (const tab of document.querySelectorAll('.demo-tab')) {
  tab.addEventListener('click', () => {
    for (const other of document.querySelectorAll('.demo-tab')) {
      const active = other === tab; other.classList.toggle('active', active); other.setAttribute('aria-pressed', String(active));
    }
    demoVideo.src = tab.dataset.video; demoVideo.poster = tab.dataset.poster; demoVideo.load();
    document.querySelector('#demo-caption').textContent = tab.dataset.caption;
    document.querySelector('#demo-open').href = tab.dataset.video;
    if (!matchMedia('(prefers-reduced-motion: reduce)').matches) demoVideo.play().catch(() => {});
  });
}
const summary = document.querySelector('.presentation-summary');
summary?.addEventListener('toggle', () => { if (!summary.open) summary.querySelector('video').pause(); });
