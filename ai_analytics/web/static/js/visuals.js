/* Interactive Cosmic Big Bang Constellation, Honeycomb Hex-Map SVG, Arc Gauge & 3D Terrain */
window.AIAnalyticsViz = (function () {
  function initBigBang(canvasId, tooltipId, roster, models) {
    const canvas = document.getElementById(canvasId);
    const tooltip = document.getElementById(tooltipId);
    if (!canvas) return;
    const ctx = canvas.getContext("2d");

    // Sort roster rays cleanly and compute spoke telemetry
    const devCounts = {};
    (models || []).forEach((m) => {
      const cid = m.character_id || "david";
      devCounts[cid] = (devCounts[cid] || 0) + 1;
    });

    const centers = {};
    const nGuild = Math.max(roster.length, 1);
    roster.forEach((g, idx) => {
      const ang = (idx / nGuild) * Math.PI * 2 - Math.PI / 2;
      centers[g.character_id] = {
        ang,
        dist: 0.36 + (idx % 2) * 0.06,
        accent: g.accent || "#d4ff2a",
        name: g.name,
        faction: g.faction,
        emblem: g.emblem,
        count: g.model_count || devCounts[g.character_id] || 0,
      };
    });

    // Build luminous nodes along each Guardian's cosmic ray arranged by score/release
    const nodes = (models || []).slice(0, 220).map((m, i) => {
      const c = centers[m.character_id] || { ang: 0, accent: "#22d3ee" };
      const score = Number(m.overall_score || 35);
      const frac = Math.min(1, Math.max(0.18, (score - 20) / 70));
      const spread = (((i * 1.6180339) % 1) - 0.5) * 0.24;
      const distRatio = 0.12 + frac * 0.27 + (((i * 0.29) % 1) - 0.5) * 0.03;
      return {
        m,
        accent: c.accent,
        ang: c.ang + spread,
        distRatio,
        radius: m.is_pareto_frontier ? 5.2 : 2.8 + Math.max(0, (score - 45) / 14),
        isLeader: score >= 71,
        x: 0,
        y: 0,
      };
    });

    // Connect major release lineages within same faction
    const crossLinks = [];
    for (let i = 0; i < nodes.length - 1; i++) {
      if (nodes[i].m.character_id === nodes[i + 1].m.character_id && (i % 2 === 0)) {
        crossLinks.push([nodes[i], nodes[i + 1]]);
      }
    }

    let zoom = 1.0;
    let panX = 0;
    let panY = 0;
    let hovered = null;
    let t = 0;

    window.bigBangZoom = (factor) => {
      if (factor === 0) {
        zoom = 1.0;
        panX = 0;
        panY = 0;
      } else {
        zoom = Math.min(2.6, Math.max(0.65, zoom * factor));
      }
    };

    function resize() {
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.parentElement.getBoundingClientRect();
      canvas.width = Math.max(300, rect.width * dpr);
      canvas.height = Math.max(280, rect.height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    resize();
    window.addEventListener("resize", resize);

    function draw() {
      const rect = canvas.parentElement.getBoundingClientRect();
      const w = rect.width;
      const h = rect.height;
      const cx = w / 2 + panX;
      const cy = h * 0.53 + panY;
      const scale = Math.min(w * 0.94, h * 0.90) * zoom;
      ctx.clearRect(0, 0, w, h);

      const placedBoxes = [];
      const overlapsBox = (x, y, bw, bh) => {
        if (x < 10 || y < 44 || x + bw > w - 10 || y + bh > h - 8) return true;
        return placedBoxes.some(
          (b) => !(x + bw + 6 < b.x || x > b.x + b.w + 6 || y + bh + 4 < b.y || y > b.y + b.h + 4)
        );
      };

      // Background epoch concentric arcs (2024 / 2025 / 2026)
      [
        { r: 0.15, lbl: "2024", col: "rgba(56, 189, 248, 0.28)" },
        { r: 0.28, lbl: "2025", col: "rgba(167, 139, 250, 0.30)" },
        { r: 0.415, lbl: "2026", col: "rgba(255, 138, 60, 0.34)" },
      ].forEach((ring) => {
        ctx.strokeStyle = ring.col;
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.ellipse(cx, cy, scale * ring.r, scale * ring.r * 0.94, 0, 0, Math.PI * 2);
        ctx.stroke();
        ctx.fillStyle = "rgba(154,166,188,0.62)";
        ctx.font = "600 10px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        ctx.fillText(ring.lbl, cx, cy + scale * ring.r * 0.94 - 5);
      });

      // Radiating Guardian starburst spokes & outer ring hub pills
      Object.values(centers).forEach((g) => {
        const a = g.ang + Math.sin(t * 0.25) * 0.012;
        const gx = cx + Math.cos(a) * scale * 0.45;
        const gy = cy + Math.sin(a) * scale * 0.45 * 0.94;
        const grad = ctx.createLinearGradient(cx, cy, gx, gy);
        grad.addColorStop(0, "rgba(255,255,255,0.03)");
        grad.addColorStop(0.6, g.accent + "77");
        grad.addColorStop(1, g.accent + "00");
        ctx.strokeStyle = grad;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(gx, gy);
        ctx.stroke();

        const hubText = `${g.name.toUpperCase()} · ${g.count}`;
        ctx.font = "700 10px 'JetBrains Mono', monospace";
        const tw = ctx.measureText(hubText).width + 12;
        const th = 18;
        const rawLx = cx + Math.cos(a) * scale * 0.455;
        const rawLy = cy + Math.sin(a) * scale * 0.455 * 0.94;
        const bx = Math.max(12, Math.min(w - tw - 12, rawLx - tw / 2));
        const by = Math.max(46, Math.min(h - th - 8, rawLy - th / 2));
        placedBoxes.push({ x: bx, y: by, w: tw, h: th });

        ctx.fillStyle = "rgba(8, 10, 15, 0.86)";
        ctx.strokeStyle = g.accent + "66";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(bx, by, tw, th, 6);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = g.accent;
        ctx.textAlign = "center";
        ctx.fillText(hubText, bx + tw / 2, by + 12.5);
      });

      // Compute node positions
      nodes.forEach((n, idx) => {
        const breath = Math.sin(t * 0.7 + idx * 0.3) * 0.004;
        n.x = cx + Math.cos(n.ang) * scale * (n.distRatio + breath);
        n.y = cy + Math.sin(n.ang) * scale * (n.distRatio + breath) * 0.94;
      });

      // Dotted lineage rays between sibling releases
      ctx.setLineDash([2, 3]);
      ctx.lineWidth = 0.75;
      crossLinks.forEach(([a, b]) => {
        ctx.strokeStyle = a.accent + "35";
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      });
      ctx.setLineDash([]);

      // Draw glowing model stars
      nodes.forEach((n) => {
        const isHov = hovered === n;
        const col = n.m.is_pareto_frontier ? "#d4ff2a" : n.accent;
        if (n.isLeader || isHov) {
          const g = ctx.createRadialGradient(n.x, n.y, 0.5, n.x, n.y, n.radius * 3.8);
          g.addColorStop(0, col + "cc");
          g.addColorStop(1, col + "00");
          ctx.fillStyle = g;
          ctx.beginPath();
          ctx.arc(n.x, n.y, n.radius * 3.8, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.beginPath();
        ctx.arc(n.x, n.y, isHov ? n.radius + 2.5 : n.radius, 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.fill();
        if (n.m.is_pareto_frontier || isHov) {
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.2;
          ctx.stroke();
        }
      });

      // Collision-free callout labels for frontier leaders (hovered always wins)
      const labelNodes = nodes
        .filter((n) => n === hovered || n.m.overall_score >= 73.5 || (n.m.is_pareto_frontier && n.m.overall_score >= 66))
        .sort((a, b) => {
          if (a === hovered) return -1;
          if (b === hovered) return 1;
          return (b.m.overall_score || 0) - (a.m.overall_score || 0);
        });

      ctx.font = "600 10.5px 'Plus Jakarta Sans', sans-serif";
      labelNodes.forEach((n) => {
        const isHov = n === hovered;
        const lbl = n.m.name;
        const tw = ctx.measureText(lbl).width + 10;
        const th = 16;
        const candidates = [
          { x: n.x + 8, y: n.y - 8 },
          { x: n.x - tw - 8, y: n.y - 8 },
          { x: n.x + 6, y: n.y - 22 },
          { x: n.x + 6, y: n.y + 8 },
        ];
        let picked = isHov ? candidates[0] : null;
        if (!picked) {
          for (const c of candidates) {
            if (!overlapsBox(c.x, c.y, tw, th)) {
              picked = c;
              break;
            }
          }
        }
        if (!picked) return;
        placedBoxes.push({ x: picked.x, y: picked.y, w: tw, h: th });

        ctx.fillStyle = isHov ? "rgba(8, 10, 15, 0.95)" : "rgba(8, 10, 15, 0.72)";
        ctx.beginPath();
        ctx.roundRect(picked.x, picked.y, tw, th, 4);
        ctx.fill();
        if (isHov) {
          ctx.strokeStyle = "#d4ff2a";
          ctx.lineWidth = 1;
          ctx.stroke();
        }
        ctx.fillStyle = n.m.is_pareto_frontier ? "#d4ff2a" : "#f3f6fb";
        ctx.textAlign = "left";
        ctx.fillText(lbl, picked.x + 5, picked.y + 11.5);
      });

      // Supernova center singularity
      const core = ctx.createRadialGradient(cx, cy, 1, cx, cy, 34);
      core.addColorStop(0, "rgba(255, 255, 255, 0.95)");
      core.addColorStop(0.25, "rgba(212, 255, 42, 0.6)");
      core.addColorStop(1, "rgba(212, 255, 42, 0)");
      ctx.fillStyle = core;
      ctx.beginPath();
      ctx.arc(cx, cy, 34, 0, Math.PI * 2);
      ctx.fill();

      t += 0.016;
      requestAnimationFrame(draw);
    }
    requestAnimationFrame(draw);

    canvas.addEventListener("mousemove", (ev) => {
      const rect = canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;
      let hit = null;
      let best = 16;
      nodes.forEach((n) => {
        const d = Math.hypot(n.x - mx, n.y - my);
        if (d < best) {
          best = d;
          hit = n;
        }
      });
      hovered = hit;
      canvas.style.cursor = hit ? "pointer" : "default";
      if (hit && tooltip) {
        const m = hit.m;
        const sc = m.overall_score ? Number(m.overall_score).toFixed(1) : "—";
        const pr = m.blended_price_per_m != null ? `$${Number(m.blended_price_per_m).toFixed(2)}/1M` : "Research";
        tooltip.style.display = "block";
        tooltip.style.left = Math.min(rect.width - 230, mx + 14) + "px";
        tooltip.style.top = Math.max(12, my - 14) + "px";
        tooltip.innerHTML =
          `<div style="font-weight:800;font-size:0.9rem;color:#fff">${m.name}</div>` +
          `<div style="color:${hit.accent};font-size:0.74rem;margin:2px 0 5px">${m.character ? m.character.name : ""} · ${m.developer_label || m.developer}</div>` +
          `<div class="mono" style="font-size:0.76rem">Rasch <b style="color:#d4ff2a">${sc}</b> · ${pr}</div>`;
      } else if (tooltip) {
        tooltip.style.display = "none";
      }
    });

    canvas.addEventListener("mouseleave", () => {
      hovered = null;
      if (tooltip) tooltip.style.display = "none";
    });
    canvas.addEventListener("click", () => {
      if (hovered && hovered.m) {
        window.location.href = `/models/${hovered.m.developer}/${hovered.m.slug}`;
      }
    });
  }

  function initTerrain3D(canvasId, points) {
    const canvas = document.getElementById(canvasId);
    const valid = (points || []).slice(-120);
    if (!canvas || !valid.length) return;
    const ctx = canvas.getContext("2d");
    let rot = 0.55;
    let tilt = 0.52;
    let dragging = false;
    let lastX = 0;

    function resize() {
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.parentElement.getBoundingClientRect();
      canvas.width = Math.max(300, rect.width * dpr);
      canvas.height = Math.max(280, rect.height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    resize();
    window.addEventListener("resize", resize);

    canvas.addEventListener("mousedown", (e) => { dragging = true; lastX = e.clientX; });
    window.addEventListener("mouseup", () => { dragging = false; });
    window.addEventListener("mousemove", (e) => {
      if (!dragging) return;
      rot += (e.clientX - lastX) * 0.008;
      lastX = e.clientX;
    });

    const minTs = Math.min(...valid.map((p) => Date.parse(p.release_date || "2024-01-01") || 0));
    const maxTs = Math.max(...valid.map((p) => Date.parse(p.release_date || "2026-11-01") || 1));

    function draw() {
      const rect = canvas.parentElement.getBoundingClientRect();
      const w = rect.width;
      const h = rect.height;
      const cx = w / 2;
      const cy = h * 0.59;
      ctx.clearRect(0, 0, w, h);
      if (!dragging) rot += 0.003;

      const cosR = Math.cos(rot), sinR = Math.sin(rot);
      function proj(x, y, z) {
        const rx = x * cosR - z * sinR;
        const rz = x * sinR + z * cosR;
        const ry = y * Math.cos(tilt) - rz * Math.sin(tilt);
        const depth = 4.1 + (y * Math.sin(tilt) + rz * Math.cos(tilt));
        const s = Math.min(w, h) * 0.92 / Math.max(1.4, depth);
        return { sx: cx + rx * s, sy: cy - ry * s, depth };
      }

      ctx.strokeStyle = "rgba(148,163,184,0.16)";
      ctx.lineWidth = 1;
      for (let g = -1; g <= 1; g += 0.333) {
        const a = proj(g, 0, -1), b = proj(g, 0, 1);
        ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();
        const c = proj(-1, 0, g), d = proj(1, 0, g);
        ctx.beginPath(); ctx.moveTo(c.sx, c.sy); ctx.lineTo(d.sx, d.sy); ctx.stroke();
      }

      const projected = valid.map((p) => {
        const ts = Date.parse(p.release_date || "2025-01-01") || minTs;
        const nx = ((ts - minTs) / Math.max(1, maxTs - minTs)) * 2 - 1;
        const pr = Number(p.blended_price || 1.0);
        const nz = (Math.min(2, Math.max(-1.5, Math.log10(Math.max(0.03, pr)))) / 2) * 0.85;
        const ny = (Number(p.score || 40) / 100) * 1.5;
        return { p, pt: proj(nx, ny, nz), base: proj(nx, 0, nz) };
      });
      projected.sort((a, b) => b.pt.depth - a.pt.depth);

      projected.forEach(({ p, pt, base }) => {
        const col = p.is_open_weights ? "#22d3ee" : "#d4ff2a";
        ctx.strokeStyle = col + "55";
        ctx.lineWidth = 1.6;
        ctx.beginPath(); ctx.moveTo(base.sx, base.sy); ctx.lineTo(pt.sx, pt.sy); ctx.stroke();
        ctx.fillStyle = col;
        ctx.beginPath(); ctx.arc(pt.sx, pt.sy, 4.4, 0, Math.PI * 2); ctx.fill();
      });

      requestAnimationFrame(draw);
    }
    requestAnimationFrame(draw);
  }

  function renderHoneycombHexMap(svgId, models, domains) {
    const svg = document.getElementById(svgId);
    if (!svg || !models || !models.length) return;
    const cols = Math.min(24, models.length);
    const rows = domains.length;
    const r = 13.5;
    const dx = Math.sqrt(3) * r + 3;
    const dy = 1.5 * r + 3;
    const leftPad = 92;
    const topPad = 24;
    const width = leftPad + cols * dx + 26;
    const height = topPad + rows * dy + 28;
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

    function hexColor(v) {
      if (v == null) return "rgba(255,255,255,0.045)";
      const t = Math.min(1, Math.max(0, (v - 25) / 62));
      if (t < 0.28) return "#3b42b8";
      if (t < 0.50) return "#7c3aed";
      if (t < 0.68) return "#db2777";
      if (t < 0.84) return "#f97316";
      return "#facc15";
    }

    const domLabels = {
      coding: "Coding",
      reasoning: "Reasoning",
      math: "Math",
      science: "Science",
      chat: "General",
      vision: "Vision",
      long_context: "Long Ctx",
    };

    let out = "";
    domains.forEach((dom, ri) => {
      const cy = topPad + ri * dy;
      out += `<text x="6" y="${cy + 4}" fill="#9aa6bc" font-size="10.5" font-weight="600" font-family="Plus Jakarta Sans,sans-serif">${domLabels[dom] || dom}</text>`;
      for (let ci = 0; ci < cols; ci++) {
        const m = models[ci];
        const ds = (m.domain_scores || {})[dom];
        const val = ds ? ds.score : null;
        const cx = leftPad + ci * dx + (ri % 2 === 1 ? dx / 2 : 0);
        const pts = [];
        for (let k = 0; k < 6; k++) {
          const a = (Math.PI / 3) * k - Math.PI / 6;
          pts.push(`${(cx + r * Math.cos(a)).toFixed(1)},${(cy + r * Math.sin(a)).toFixed(1)}`);
        }
        const fill = hexColor(val);
        const title = `${m.name} · ${domLabels[dom]}: ${val != null ? val : "Not measured"}`;
        out += `<polygon points="${pts.join(" ")}" fill="${fill}" stroke="#080a0f" stroke-width="1.2"><title>${title}</title></polygon>`;
      }
    });
    svg.innerHTML = out;
  }

  return { initBigBang, initTerrain3D, renderHoneycombHexMap };
})();
