(function () {
  const key = "ai_analytics_theme";
  const saved = localStorage.getItem(key) || "dark";
  document.documentElement.setAttribute("data-theme", saved);

  window.toggleGuildTheme = function () {
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem(key, next);
    const btn = document.getElementById("theme-toggle-btn");
    if (btn) btn.textContent = next === "dark" ? "Parchment Mode" : "Night Guild";
  };

  document.addEventListener("DOMContentLoaded", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    const btn = document.getElementById("theme-toggle-btn");
    if (btn) btn.textContent = cur === "dark" ? "Parchment Mode" : "Night Guild";
  });
})();
