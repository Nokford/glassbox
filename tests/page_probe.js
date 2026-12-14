/* Clicks through a glassbox page as a person would and writes what it saw. */
(async () => {
  const results = [];
  const check = (name, ok, detail) => results.push({name, ok: !!ok, detail: ok ? "" : String(detail)});
  const wait = ms => new Promise(r => setTimeout(r, ms));
  const at = (elm, fx, fy) => {
    const r = elm.getBoundingClientRect();
    return {clientX: r.left + r.width * fx, clientY: r.top + r.height * fy, bubbles: true};
  };
  const fire = (elm, type, fx = 0.5, fy = 0.5) => elm.dispatchEvent(new PointerEvent(type, at(elm, fx, fy)));
  const clickAt = (elm, fx, fy) => elm.dispatchEvent(new MouseEvent("click", at(elm, fx, fy)));
  const tipText = () => (tip.style.display === "block" ? tip.textContent : "");
  const readout = () => $("readout").textContent;
  try {
    check("no error while loading", window.__errors.length === 0, window.__errors.join(" | "));
    check("title shown", $("title").textContent === D.title && D.title.length > 0, $("title").textContent);
    check("slider covers the frames", +$("slider").max === F.length - 1, $("slider").max);

    // every frame of every timeline can be shown
    for (let t = 0; t < TL.length; t++) {
      setTimeline(t);
      for (let i = 0; i < F.length; i++) show(i);
    }
    setTimeline(0);
    check("every frame of every timeline shows without error", window.__errors.length === 0, window.__errors.join(" | "));

    // slider
    const mid = Math.floor(F.length / 2);
    $("slider").value = mid;
    $("slider").dispatchEvent(new Event("input", {bubbles: true}));
    check("slider moves to a step", cur === mid && readout().startsWith(`step ${F[mid].step} `), readout());

    // play, pause, play to the end, play again from the start
    show(0);
    $("play").click();
    check("play: button says Pause", $("play").textContent === "Pause", $("play").textContent);
    await wait(400);
    check("play: steps advance", cur >= 2, cur);
    $("play").click();
    const paused = cur;
    await wait(400);
    check("pause: stops and says Play", cur === paused && $("play").textContent === "Play", `${cur} ${paused}`);
    show(F.length - 2);
    $("play").click();
    await wait(600);
    check("play stops at the last step", cur === F.length - 1 && $("play").textContent === "Play", `${cur} ${$("play").textContent}`);
    $("play").click();
    await wait(200);
    check("play at the end starts again from the first step", cur < F.length - 1 && cur >= 0 && $("play").textContent === "Pause", cur);
    $("slider").value = 1;
    $("slider").dispatchEvent(new Event("input", {bubbles: true}));
    check("moving the slider stops the play", $("play").textContent === "Play" && cur === 1, cur);

    // loss chart
    const hit = $("loss").querySelector("rect");
    fire(hit, "pointermove", 0.5);
    check("loss: hover shows a tooltip", /loss at step \d+/.test(tipText()), tipText());
    if (TL.length > 1) check("loss: tooltip lists the timelines", TL.every(t => !t.frames.find(f => f.step === F[nearestFrame((stepMin + stepMax) / 2)].step) || tipText().includes(t.name)), tipText());
    fire(hit, "pointerleave");
    check("loss: leaving hides the tooltip", tipText() === "", tipText());
    clickAt(hit, 0.999, 0.5);
    check("loss: a click at the right edge goes to the last step", cur === F.length - 1, cur);
    clickAt(hit, 0.001, 0.5);
    check("loss: a click at the left edge goes to the first step", cur === 0, cur);
    check("loss: table has a row for each frame", $("loss-table").rows.length === F.length + 1, $("loss-table").rows.length);
    check("loss: one line for each timeline", $("loss").querySelectorAll("path.line").length === TL.length);
    check("loss: no line has a broken path", [...$("loss").querySelectorAll("path.line")].every(p => !/NaN|undefined|Infinity/.test(p.getAttribute("d"))));

    // graph
    if (S) {
      show(F.length - 1);
      const nodes = [...$("graph").querySelectorAll(".node")];
      check("graph: a box for each value", nodes.length === S.ops.length, nodes.length);
      check("graph: an edge for each use", $("graph").querySelectorAll(".edge").length === S.edges.length);
      check("graph: no box off the drawing", nodes.every(n => !/NaN/.test(n.getAttribute("transform"))));
      const pi = G.nodes.findIndex(n => n.param);
      nodes[pi].dispatchEvent(new MouseEvent("click", {bubbles: true}));
      const text = $("explain").textContent;
      check("graph: clicking a parameter explains it", sel === pi && text.includes("Chain rule") && text.includes("a parameter"), text);
      const shown = (text.match(/gradient: (.+?)\.$/) || [])[1];
      check("graph: the product of slopes is the gradient shown", shown === fmt(F[cur].grad[pi]), `${shown} vs ${fmt(F[cur].grad[pi])}`);
      check("graph: the ways to the loss are lit", $("graph").classList.contains("has-sel") && $("graph").querySelectorAll(".edge.on").length > 0);
      // the same for every parameter at several frames: the sum over paths equals the gradient
      let worst = 0;
      for (const i of [0, mid, F.length - 1]) {
        show(i);
        G.nodes.forEach((n, k) => {
          const paths = pathsToRoot(k, 5000);
          const sum = paths.map(p => p.reduce((a, e) => a * F[i].local[e], 1)).reduce((a, b) => a + b, 0);
          const g = k === G.root ? 1 : F[i].grad[k];
          worst = Math.max(worst, Math.abs(sum - g) / (Math.abs(g) + 1e-9));
        });
      }
      check("graph: for every box, slopes multiplied along the ways add up to its gradient", worst < 1e-3, worst);
      show(F.length - 1);
      nodes[pi].dispatchEvent(new MouseEvent("click", {bubbles: true}));
      check("graph: clicking it again deselects", sel === null && !$("graph").classList.contains("has-sel"));
      nodes[G.root].dispatchEvent(new KeyboardEvent("keydown", {key: "Enter", bubbles: true}));
      check("graph: Enter selects, and the loss explains itself", sel === G.root && $("explain").textContent.includes("Its own gradient is 1"), $("explain").textContent);
      nodes[G.root].dispatchEvent(new KeyboardEvent("keydown", {key: " ", bubbles: true}));
      check("graph: Space deselects", sel === null);
      const op = G.nodes.findIndex(n => !n.leaf && n.name === "tanh");
      nodes[op].dispatchEvent(new MouseEvent("click", {bubbles: true}));
      check("graph: an operation says how it was computed", /Computed as tanh\(/.test($("explain").textContent), $("explain").textContent);
      nodes[op].dispatchEvent(new MouseEvent("click", {bubbles: true}));
    } else {
      check("graph card hidden when no graph was recorded", $("graph-card").style.display === "none");
    }

    // surface
    if (F[0].surface) {
      fire($("surface"), "pointermove", 0.3, 0.3);
      check("surface: hover shows the model's output", /model output at/.test(tipText()), tipText());
      fire($("surface"), "pointermove", 0.9999, 0.0001);
      check("surface: hover at the corner works", /model output at/.test(tipText()), tipText());
      fire($("surface"), "pointerleave");
      check("surface: leaving hides the tooltip", tipText() === "");
    } else {
      check("surface card hidden when no surface was recorded", $("surface-card").style.display === "none");
    }

    // timelines
    if (TL.length > 1) {
      const buttons = [...$("timelines").querySelectorAll("button")];
      check("timelines: a button for each", buttons.length === TL.length, buttons.length);
      for (let t = TL.length - 1; t >= 0; t--) {
        setTimeline(0);
        show(nearestFrame(TL[t].from === null ? F[F.length - 1].step : TL[t].from));
        const step = F[cur].step;
        buttons[t].click();
        check(`timelines: choosing "${TL[t].name}" keeps the step`,
              tl === t && buttons[t].getAttribute("aria-pressed") === "true" && +$("slider").max === F.length - 1 && F[cur].step === step,
              `${tl} ${F[cur].step} ${step}`);
        check(`timelines: only "${TL[t].name}" is marked as chosen`, buttons.filter(b => b.getAttribute("aria-pressed") === "true").length === 1);
        show(F.length - 1);
        check(`timelines: "${TL[t].name}" shows its last step`, readout().startsWith(`step ${TL[t].frames[TL[t].frames.length - 1].step} `), readout());
      }
      $("play").click();
      buttons[1].click();
      check("timelines: changing timeline stops the play", $("play").textContent === "Play");
      buttons[0].click();
    } else {
      check("timeline buttons hidden with one timeline", $("timelines").style.display === "none");
    }

    // doctor
    if (hasDoctor) {
      const bad = F.findIndex(f => (f.findings || []).length);
      if (bad >= 0) {
        show(F.length - 1);
        $("doctor-summary").querySelector("button").click();
        check("doctor: 'Go to the first' goes to the first finding", cur === bad, `${cur} ${bad}`);
        check("doctor: findings are listed", $("findings").querySelectorAll(".kind").length === F[bad].findings.length);
        check("doctor: a mark under the chart for each step with findings", $("loss").querySelectorAll(".flag").length === F.filter(f => (f.findings || []).length).length);
      }
      const clean = F.findIndex(f => !(f.findings || []).length);
      if (clean >= 0) {
        show(clean);
        check("doctor: a step without findings says so", $("findings").textContent.includes("nothing wrong found"), $("findings").textContent);
      }
    } else {
      check("doctor card hidden when nothing was checked", $("doctor-row").style.display === "none");
    }

    // images
    if (D.examples) {
      const btns = [...$("thumbs").querySelectorAll("button")];
      check("images: a thumbnail for each example", btns.length === D.examples.length, btns.length);
      btns[3].click();
      check("images: clicking one selects it", ex === 3 && btns[3].getAttribute("aria-pressed") === "true" && btns.filter(b => b.getAttribute("aria-pressed") === "true").length === 1);
      const cells = [...$("bars").children];
      check("images: a bar for each class", cells.length === 3 * F[cur].probabilities[3].length, cells.length);
      const total = cells.filter((c, i) => i % 3 === 2).map(c => parseFloat(c.textContent)).reduce((a, b) => a + b, 0);
      check("images: the percentages add up to 100", Math.abs(total - 100) < 1.5, total);
      check("images: the right answer is marked once", cells.filter(c => c.textContent.includes("(right answer)")).length === 1);
      check("images: the model's answer is marked once", cells.filter(c => c.textContent.includes("its answer")).length === 1);
      show(0); const first = btns.map(b => b.textContent).join();
      show(F.length - 1);
      check("images: answers change as it learns", btns.map(b => b.textContent).join() !== first);
      const right = btns.filter(b => b.textContent.includes("✓")).length;
      const really = D.examples.filter((e, i) => best(F[cur].probabilities[i]) === e[1]).length;
      check("images: the ticks match the answers", right === really, `${right} ${really}`);
      const cvs = [...$("neurons").querySelectorAll("canvas")];
      check("images: a picture for each hidden neuron", cvs.length === F[0].neurons.length, cvs.length);
      fire(cvs[2], "pointermove", 0.5, 0.5);
      check("images: hovering a neuron shows a weight", /weight of neuron 2 for pixel/.test(tipText()), tipText());
      fire(cvs[2], "pointerleave");
      const px = $("ex-img").getContext("2d").getImageData(0, 0, 8, 8).data;
      check("images: the image is drawn", new Set(px).size > 2);
    } else {
      check("image cards hidden when no images were recorded", $("digits-row").style.display === "none");
    }

    check("no error at any point", window.__errors.length === 0, window.__errors.join(" | "));
  } catch (e) {
    check("the test itself ran to the end", false, e.stack || e);
  }
  const pre = document.createElement("pre");
  pre.id = "test-results";
  pre.textContent = JSON.stringify(results);
  document.body.appendChild(pre);
})();
