
(() => {
  const buttons = [...document.querySelectorAll('[data-filter]')];
  const live = document.getElementById('filter-status');
  function apply(mode) {
    buttons.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.filter === mode)));
    document.querySelectorAll('[data-modality]:not(.chart-row)').forEach(el => {
      el.hidden = mode !== 'all' && el.dataset.modality.toLowerCase() !== mode;
    });
    document.querySelectorAll('svg[data-filter-chart]').forEach(svg => {
      let count = 0;
      svg.querySelectorAll('.chart-row').forEach(row => {
        const show = mode === 'all' || row.dataset.modality.toLowerCase() === mode;
        row.style.display = show ? '' : 'none';
        if (show) row.setAttribute('transform', `translate(0,${72 + 52 * count++})`);
      });
      const y = 72 + 52 * count - 12;
      svg.querySelector('.chart-axis').setAttribute('transform', `translate(0,${y})`);
      svg.querySelectorAll('[data-grid]').forEach(line => line.setAttribute('y2', String(y)));
      svg.setAttribute('viewBox', `0 0 1120 ${y + 74}`);
    });
    live.textContent = mode === 'all' ? 'Showing CT and MRI separately; no pooled result.' : `Showing ${mode.toUpperCase()} rows. Each cohort remains a separate comparison.`;
  }
  buttons.forEach(button => button.addEventListener('click', () => apply(button.dataset.filter)));
  apply('all');
})();
