/* Real-time HTML5 Canvas renderer & WebSocket client for AWR1843BOOST Dashboard */

(() => {
  const MAX_HISTORY = 140; // 14 seconds @ 10 Hz
  const mdsHistory = [];
  const hsHistory = [];
  let latestData = null;

  // Build Jet/Turbo-inspired 256-entry RGB colormap LUT matching radar spectra
  const LUT = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let r = 0, g = 0, b = 0;
    if (t < 0.22) {
      const u = t / 0.22;
      r = 14;
      g = Math.round(24 + u * 65);
      b = Math.round(95 + u * 135);
    } else if (t < 0.5) {
      const u = (t - 0.22) / 0.28;
      r = Math.round(10 + u * 35);
      g = Math.round(89 + u * 145);
      b = Math.round(230 - u * 45);
    } else if (t < 0.78) {
      const u = (t - 0.5) / 0.28;
      r = Math.round(45 + u * 205);
      g = Math.round(234 - u * 35);
      b = Math.round(185 - u * 165);
    } else {
      const u = (t - 0.78) / 0.22;
      r = 255;
      g = Math.round(199 - u * 155);
      b = Math.round(20 + u * 15);
    }
    LUT[i * 3] = Math.min(255, Math.max(0, r));
    LUT[i * 3 + 1] = Math.min(255, Math.max(0, g));
    LUT[i * 3 + 2] = Math.min(255, Math.max(0, b));
  }

  const cvRD = document.getElementById("canvas-rd");
  const cvMDS = document.getElementById("canvas-mds");
  const cvHS = document.getElementById("canvas-hs");
  const cvRoom = document.getElementById("canvas-room");

  const offscreen = document.createElement("canvas");
  const offCtx = offscreen.getContext("2d");

  function drawAxesLabels(ctx, w, h, pad, xLabel, yLabel, xTicks, yTicks) {
    ctx.save();
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
    ctx.strokeRect(pad.l, pad.t, w - pad.l - pad.r, h - pad.t - pad.b);

    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px Inter, sans-serif";
    ctx.textAlign = "center";
    for (const tk of xTicks) {
      const px = pad.l + tk.u * (w - pad.l - pad.r);
      ctx.fillText(tk.label, px, h - pad.b + 14);
    }
    ctx.fillText(xLabel, pad.l + (w - pad.l - pad.r) / 2, h - 5);

    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const tk of yTicks) {
      const py = pad.t + (1 - tk.u) * (h - pad.t - pad.b);
      ctx.fillText(tk.label, pad.l - 6, py);
    }
    ctx.save();
    ctx.translate(13, pad.t + (h - pad.t - pad.b) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();
    ctx.restore();
  }

  function renderRD(data) {
    const ctx = cvRD.getContext("2d");
    const w = cvRD.width, h = cvRD.height;
    const pad = { l: 48, r: 14, t: 12, b: 36 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    ctx.fillStyle = "#050912";
    ctx.fillRect(0, 0, w, h);

    const grid = data.rd_uint8;
    const rows = grid.length;
    const cols = rows ? grid[0].length : 0;
    if (rows > 0 && cols > 0) {
      offscreen.width = cols;
      offscreen.height = rows;
      const img = offCtx.createImageData(cols, rows);
      for (let r = 0; r < rows; r++) {
        const yFlip = rows - 1 - r; // range 0 at bottom, max at top
        const rowArr = grid[r];
        for (let c = 0; c < cols; c++) {
          const idx = Math.min(255, Math.max(0, rowArr[c])) * 3;
          const p = (yFlip * cols + c) * 4;
          img.data[p] = LUT[idx];
          img.data[p + 1] = LUT[idx + 1];
          img.data[p + 2] = LUT[idx + 2];
          img.data[p + 3] = 255;
        }
      }
      offCtx.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(offscreen, pad.l, pad.t, pw, ph);
    }

    // Draw red µRD bounding box (Fig. 7)
    const ax = data.axes;
    const box = data.mu_rd_box;
    const x0 = pad.l + ((box.v_min_mps - ax.v_min) / (ax.v_max - ax.v_min)) * pw;
    const x1 = pad.l + ((box.v_max_mps - ax.v_min) / (ax.v_max - ax.v_min)) * pw;
    const y0 = pad.t + (1 - (box.d_max_m - ax.d_min) / (ax.d_max - ax.d_min)) * ph;
    const y1 = pad.t + (1 - (box.d_min_m - ax.d_min) / (ax.d_max - ax.d_min)) * ph;
    ctx.save();
    ctx.strokeStyle = "#ef4444";
    ctx.lineWidth = 2;
    ctx.strokeRect(x0, y0, Math.max(4, x1 - x0), Math.max(4, y1 - y0));
    ctx.fillStyle = "#ef4444";
    ctx.font = "bold 11px Inter, sans-serif";
    ctx.fillText("µRD", Math.min(w - 36, x1 + 4), Math.max(pad.t + 12, y0 + 10));
    ctx.restore();

    drawAxesLabels(
      ctx, w, h, pad,
      "Velocity (m/s)", "Distance (m)",
      [
        { u: 0, label: ax.v_min.toFixed(1) },
        { u: 0.25, label: (ax.v_min / 2).toFixed(1) },
        { u: 0.5, label: "0.0" },
        { u: 0.75, label: (ax.v_max / 2).toFixed(1) },
        { u: 1.0, label: ax.v_max.toFixed(1) },
      ],
      [
        { u: 0, label: "0" },
        { u: 0.33, label: (ax.d_max * 0.33).toFixed(1) },
        { u: 0.67, label: (ax.d_max * 0.67).toFixed(1) },
        { u: 1.0, label: ax.d_max.toFixed(1) },
      ]
    );
  }

  function renderWaterfall(canvas, history, numRows, axMin, axMax, xLabel, yLabel, yTicks, overlayLines) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    const pad = { l: 48, r: 14, t: 12, b: 36 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    ctx.fillStyle = "#050912";
    ctx.fillRect(0, 0, w, h);

    if (history.length > 0 && numRows > 0) {
      let maxVal = 0.25;
      for (const col of history) {
        for (let r = 0; r < col.length; r++) {
          if (col[r] > maxVal) maxVal = col[r];
        }
      }
      const cols = MAX_HISTORY;
      offscreen.width = cols;
      offscreen.height = numRows;
      const img = offCtx.createImageData(cols, numRows);
      const startCol = cols - history.length;

      for (let tIdx = 0; tIdx < history.length; tIdx++) {
        const colArr = history[tIdx];
        const cx = startCol + tIdx;
        for (let r = 0; r < numRows; r++) {
          const yFlip = numRows - 1 - r;
          const norm = Math.min(1, Math.max(0, Math.sqrt(colArr[r] / maxVal)));
          const lutIdx = Math.round(norm * 255) * 3;
          const p = (yFlip * cols + cx) * 4;
          img.data[p] = LUT[lutIdx];
          img.data[p + 1] = LUT[lutIdx + 1];
          img.data[p + 2] = LUT[lutIdx + 2];
          img.data[p + 3] = 255;
        }
      }
      offCtx.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(offscreen, pad.l, pad.t, pw, ph);
    }

    // Draw horizontal threshold lines
    for (const ln of overlayLines) {
      const u = (ln.value - axMin) / (axMax - axMin);
      if (u >= 0 && u <= 1) {
        const py = pad.t + (1 - u) * ph;
        ctx.save();
        ctx.strokeStyle = ln.color;
        ctx.lineWidth = 1.6;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(pad.l, py);
        ctx.lineTo(pad.l + pw, py);
        ctx.stroke();
        ctx.fillStyle = ln.color;
        ctx.font = "bold 10px Inter, sans-serif";
        ctx.fillText(ln.label, pad.l + 6, Math.max(pad.t + 12, py - 4));
        ctx.restore();
      }
    }

    drawAxesLabels(
      ctx, w, h, pad,
      xLabel, yLabel,
      [
        { u: 0, label: "-14s" },
        { u: 0.5, label: "-7s" },
        { u: 1.0, label: "Now" },
      ],
      yTicks
    );
  }

  function renderRoomMap(data) {
    const ctx = cvRoom.getContext("2d");
    const w = cvRoom.width, h = cvRoom.height;
    ctx.fillStyle = "#050912";
    ctx.fillRect(0, 0, w, h);

    const room = data.room_profile.room;
    const zones = data.room_profile.furniture_zones || {};
    const pad = { l: 38, r: 18, t: 18, b: 30 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    const halfW = room.width_m / 2;
    const maxY = Math.max(room.depth_m, data.axes.d_max);
    const toPx = (xm, ym) => [
      pad.l + ((xm + halfW) / room.width_m) * pw,
      pad.t + (1 - ym / maxY) * ph,
    ];

    // Cartesian room box & grid
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1;
    ctx.strokeRect(pad.l, pad.t, pw, ph);

    const [radX, radY] = toPx(0, 0);

    // Polar range rings
    ctx.save();
    ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
    ctx.setLineDash([4, 4]);
    const scaleX = pw / room.width_m;
    const scaleY = ph / maxY;
    for (let r = 1; r <= 4; r++) {
      ctx.beginPath();
      ctx.ellipse(radX, radY, r * scaleX, r * scaleY, 0, Math.PI, 2 * Math.PI);
      ctx.stroke();
      ctx.fillStyle = "#64748b";
      ctx.font = "10px Inter, sans-serif";
      ctx.fillText(`${r}m`, radX + 4, radY - r * scaleY + 12);
    }
    ctx.restore();

    // Draw calibrated furniture polar sectors
    const zoneStyles = {
      door: { fill: "rgba(244, 114, 182, 0.20)", stroke: "#f472b6", label: "DOOR" },
      chair: { fill: "rgba(245, 158, 11, 0.22)", stroke: "#f59e0b", label: "CHAIR" },
      bed: { fill: "rgba(167, 139, 250, 0.22)", stroke: "#a78bfa", label: "BED" },
    };

    for (const [name, z] of Object.entries(zones)) {
      const st = zoneStyles[name] || { fill: "rgba(56,189,248,0.18)", stroke: "#38bdf8", label: name.toUpperCase() };
      ctx.save();
      ctx.fillStyle = st.fill;
      ctx.strokeStyle = st.stroke;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      const steps = 16;
      for (let i = 0; i <= steps; i++) {
        const th = ((z.theta_min + (z.theta_max - z.theta_min) * (i / steps)) * Math.PI) / 180;
        const [px, py] = toPx(z.d_max * Math.sin(th), z.d_max * Math.cos(th));
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      for (let i = steps; i >= 0; i--) {
        const th = ((z.theta_min + (z.theta_max - z.theta_min) * (i / steps)) * Math.PI) / 180;
        const [px, py] = toPx(z.d_min * Math.sin(th), z.d_min * Math.cos(th));
        ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      const midTh = (((z.theta_min + z.theta_max) / 2) * Math.PI) / 180;
      const midD = (z.d_min + z.d_max) / 2;
      const [lx, ly] = toPx(midD * Math.sin(midTh), midD * Math.cos(midTh));
      ctx.fillStyle = st.stroke;
      ctx.font = "bold 11px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(st.label, lx, ly + 4);
      ctx.restore();
    }

    // Fading motion trail
    const trail = data.trail || [];
    if (trail.length > 1) {
      ctx.save();
      for (let i = 1; i < trail.length; i++) {
        const p0 = trail[i - 1];
        const p1 = trail[i];
        const [x0, y0] = toPx(p0.d0_m * Math.sin((p0.theta1_deg * Math.PI) / 180), p0.d0_m * Math.cos((p0.theta1_deg * Math.PI) / 180));
        const [x1, y1] = toPx(p1.d0_m * Math.sin((p1.theta1_deg * Math.PI) / 180), p1.d0_m * Math.cos((p1.theta1_deg * Math.PI) / 180));
        ctx.strokeStyle = `rgba(56, 189, 248, ${0.15 + 0.75 * (i / trail.length)})`;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.stroke();
      }
      ctx.restore();
    }

    // Radar unit triangle at bottom center
    ctx.save();
    ctx.fillStyle = "#10b981";
    ctx.fillRect(radX - 18, radY - 6, 36, 8);
    ctx.fillStyle = "#cbd5e1";
    ctx.font = "bold 10px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("AWR1843BOOST (1.2m)", radX, radY + 18);
    ctx.restore();

    // Live target marker
    if (data.classification.target_present && !data.classification.is_clutter) {
      const rad = (data.theta1_deg * Math.PI) / 180;
      const [tx, ty] = toPx(data.d0_m * Math.sin(rad), data.d0_m * Math.cos(rad));
      ctx.save();
      ctx.fillStyle = "rgba(56, 189, 248, 0.28)";
      ctx.beginPath();
      ctx.arc(tx, ty, 13, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#38bdf8";
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(tx, ty, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }
  }

  function updateUI(data) {
    latestData = data;
    mdsHistory.push(data.mds_full);
    if (mdsHistory.length > MAX_HISTORY) mdsHistory.shift();
    hsHistory.push(data.hs_column);
    if (hsHistory.length > MAX_HISTORY) hsHistory.shift();

    const ax = data.axes;
    const cls = data.classification;

    document.getElementById("chip-frame").textContent = `Frame #${data.frame_index}`;
    document.getElementById("note-vthresh").textContent = `Threshold: ±${cls.velocity_threshold_mps.toFixed(3)} m/s`;
    document.getElementById("note-hthresh").textContent = `Threshold T_height: ${cls.height_threshold_m.toFixed(2)} m`;
    document.getElementById("note-target-coords").textContent = `d₀: ${data.d0_m.toFixed(2)} m · θ₁: ${data.theta1_deg.toFixed(1)}°`;
    document.getElementById("note-gt").textContent = data.ground_truth
      ? `Ground Truth: ${data.ground_truth.state} (${data.ground_truth.zone})`
      : `Mode: ${data.source}`;

    const heroEl = document.getElementById("hero-state");
    heroEl.textContent = cls.smoothed_state;
    heroEl.className = "hero-state";
    const sLower = cls.smoothed_state.toLowerCase();
    if (sLower.includes("walk")) heroEl.classList.add("state-walking");
    else if (sLower.includes("stand")) heroEl.classList.add("state-standing");
    else if (sLower.includes("sit")) heroEl.classList.add("state-sitting");
    else if (sLower.includes("ly")) heroEl.classList.add("state-lying");
    else if (sLower.includes("coming")) heroEl.classList.add("state-door");
    else heroEl.classList.add("state-none");

    const clutterBanner = document.getElementById("clutter-banner");
    clutterBanner.classList.toggle("hidden", !cls.is_clutter);

    document.getElementById("m-vel-cls").textContent = cls.velocity_state;
    document.getElementById("m-height-cls").textContent = cls.height_state;
    document.getElementById("m-zone").textContent = cls.zone;
    document.getElementById("m-v").textContent = `${data.v_mps.toFixed(3)} m/s`;
    document.getElementById("m-h").textContent = `${data.h_m.toFixed(2)} m`;
    document.getElementById("m-pos").textContent = `${data.d0_m.toFixed(2)}m / ${data.theta1_deg.toFixed(0)}° / ${data.theta2_deg.toFixed(0)}°`;

    // Render timeline
    const tl = document.getElementById("timeline-list");
    tl.innerHTML = (data.events || [])
      .slice(0, 15)
      .map(
        (ev) =>
          `<div class="timeline-item"><strong>${ev.state}</strong><span>${ev.zone} · d=${ev.d0_m.toFixed(2)}m · θ=${ev.theta1_deg.toFixed(0)}°</span><span>t=${ev.timestamp.toFixed(1)}s</span></div>`
      )
      .join("");

    // Render all 4 canvases
    renderRD(data);
    renderWaterfall(
      cvMDS,
      mdsHistory,
      data.mds_full.length,
      ax.v_min,
      ax.v_max,
      "Time",
      "Velocity (m/s)",
      [
        { u: 0, label: ax.v_min.toFixed(1) },
        { u: 0.5, label: "0.0" },
        { u: 1.0, label: ax.v_max.toFixed(1) },
      ],
      [
        { value: cls.velocity_threshold_mps, color: "#ef4444", label: "+Δv" },
        { value: -cls.velocity_threshold_mps, color: "#ef4444", label: "-Δv" },
      ]
    );
    renderWaterfall(
      cvHS,
      hsHistory,
      data.hs_column.length,
      ax.h_min,
      ax.h_max,
      "Time",
      "Height (m)",
      [
        { u: 0, label: "0.0" },
        { u: 0.5, label: "1.2" },
        { u: 1.0, label: "2.4" },
      ],
      [{ value: cls.height_threshold_m, color: "#38bdf8", label: `T_h=${cls.height_threshold_m.toFixed(2)}m` }]
    );
    renderRoomMap(data);
  }

  function connectWS() {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${window.location.host}/ws/radar`);
    const connChip = document.getElementById("chip-conn");
    const dot = document.getElementById("conn-dot");

    ws.onopen = () => {
      connChip.textContent = "Live Stream";
      dot.classList.add("live");
    };
    ws.onmessage = (evt) => {
      const data = JSON.parse(evt.data);
      updateUI(data);
    };
    ws.onclose = () => {
      connChip.textContent = "Reconnecting…";
      dot.classList.remove("live");
      setTimeout(connectWS, 1200);
    };
  }

  async function loadInitialConfig() {
    const resp = await fetch("/api/config");
    if (!resp.ok) return;
    const cfg = await resp.json();
    const rp = cfg.room_profile;
    document.getElementById("chk-exact-phase").checked = rp.radar.use_exact_phase_shift;
    document.getElementById("chk-4rx").checked = rp.radar.use_4rx_azimuth;
    document.getElementById("inp-subj-cm").value = rp.subject.height_cm;
    document.getElementById("inp-chair-cm").value = rp.subject.chair_height_cm;
    document.getElementById("chip-fps").textContent = `${cfg.radar_params.frame_rate_hz.toFixed(1)} Hz`;
  }

  document.getElementById("btn-calibrate").addEventListener("click", async () => {
    const zone = document.getElementById("cal-zone").value;
    const dMargin = parseFloat(document.getElementById("cal-dm").value) || 0.6;
    const tMargin = parseFloat(document.getElementById("cal-tm").value) || 14.0;
    const toast = document.getElementById("cal-toast");

    const resp = await fetch("/api/calibrate_zone", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ zone, d_margin_m: dMargin, theta_margin_deg: tMargin }),
    });
    const res = await resp.json();
    if (resp.ok) {
      toast.textContent = `Saved '${zone}': d=[${res.bounds.d_min}, ${res.bounds.d_max}]m, θ=[${res.bounds.theta_min}, ${res.bounds.theta_max}]°`;
      if (latestData) {
        latestData.room_profile = res.room_profile;
        renderRoomMap(latestData);
      }
    } else {
      toast.textContent = `Calibration error: ${res.detail || "unknown"}`;
    }
  });

  document.getElementById("btn-apply-scenario").addEventListener("click", async () => {
    const scenario = document.getElementById("sel-scenario").value;
    mdsHistory.length = 0;
    hsHistory.length = 0;
    await fetch("/api/source", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "simulator", scenario }),
    });
  });

  document.getElementById("btn-apply-dsp").addEventListener("click", async () => {
    const useExact = document.getElementById("chk-exact-phase").checked;
    const use4Rx = document.getElementById("chk-4rx").checked;
    const subjCm = parseFloat(document.getElementById("inp-subj-cm").value) || 170;
    const chairCm = parseFloat(document.getElementById("inp-chair-cm").value) || 45;
    await fetch("/api/config/subject", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        use_exact_phase_shift: useExact,
        use_4rx_azimuth: use4Rx,
        height_cm: subjCm,
        chair_height_cm: chairCm,
      }),
    });
  });

  loadInitialConfig();
  connectWS();
})();
