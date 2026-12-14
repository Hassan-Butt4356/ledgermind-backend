// Dashboard charts. Colours follow the category (fixed slots), never its rank.
(function () {
  const el = document.getElementById("chart-data");
  if (!el || !window.Chart) return;
  const data = JSON.parse(el.textContent);
  const css = getComputedStyle(document.documentElement);
  const v = (name) => css.getPropertyValue(name).trim();
  const fmt = (x) => Number(x).toLocaleString(undefined, { maximumFractionDigits: 0 });

  Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
  Chart.defaults.color = v("--text-secondary");

  // Doughnut: the seven fixed-slot categories keep their colour; everything else folds into "All other".
  const slots = data.slots;
  const shown = [], rest = { category: "All other", total: 0 };
  for (const c of data.by_category) {
    if (slots.includes(c.category)) shown.push(c); else rest.total += c.total;
  }
  shown.sort((a, b) => slots.indexOf(a.category) - slots.indexOf(b.category));
  if (rest.total > 0) shown.push(rest);
  const colour = (cat) => cat === "All other" ? v("--series-rest") : v(`--series-${slots.indexOf(cat) + 1}`);
  const total = shown.reduce((s, c) => s + c.total, 0);

  new Chart(document.getElementById("doughnut"), {
    type: "doughnut",
    data: {
      labels: shown.map((c) => c.category),
      datasets: [{ data: shown.map((c) => c.total), backgroundColor: shown.map((c) => colour(c.category)),
                   borderColor: v("--surface-1"), borderWidth: 2, hoverOffset: 4 }],
    },
    options: {
      maintainAspectRatio: false, cutout: "62%",
      plugins: {
        legend: { position: "right", labels: { boxWidth: 10, boxHeight: 10, color: v("--text-primary") } },
        tooltip: { callbacks: { label: (ctx) => ` ${ctx.label}: ${fmt(ctx.parsed)} (${(ctx.parsed / total * 100).toFixed(1)}%)` } },
      },
    },
  });

  // Trend: income vs spending per month on one axis.
  new Chart(document.getElementById("trend"), {
    type: "bar",
    data: {
      labels: data.trend.map((t) => t.month),
      datasets: [
        { label: "Spending", data: data.trend.map((t) => t.spending), backgroundColor: v("--series-1"),
          borderRadius: 4, borderSkipped: "bottom", maxBarThickness: 36, categoryPercentage: 0.6, barPercentage: 0.9 },
        { label: "Income", data: data.trend.map((t) => t.income), backgroundColor: v("--series-3"),
          borderRadius: 4, borderSkipped: "bottom", maxBarThickness: 36, categoryPercentage: 0.6, barPercentage: 0.9 },
      ],
    },
    options: {
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      scales: {
        x: { grid: { display: false }, border: { color: v("--grid") } },
        y: { beginAtZero: true, grid: { color: v("--grid") }, border: { display: false }, ticks: { callback: (x) => fmt(x) } },
      },
      plugins: {
        legend: { position: "top", align: "end", labels: { boxWidth: 10, boxHeight: 10, color: v("--text-primary") } },
        tooltip: { callbacks: { label: (ctx) => ` ${ctx.dataset.label}: ${fmt(ctx.parsed.y)}` } },
      },
    },
  });
})();
