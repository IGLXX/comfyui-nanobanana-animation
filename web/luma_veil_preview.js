const { app } = window.comfyAPI.app;
const { api } = window.comfyAPI.api;

const STYLE_ID = "luma-veil-pov-stylesheet";
const CSS_URL = new URL("./luma_veil_preview.css", import.meta.url).href;
const TARGET_NODE_TYPE = "LumaVeilPreviewOverride";
const ALLOWED_INPUTS = new Set(["model"]);

function ensureStyles() {
    if (document.getElementById(STYLE_ID)) return;
    const link = document.createElement("link");
    link.id = STYLE_ID;
    link.rel = "stylesheet";
    link.href = CSS_URL;
    document.head.appendChild(link);
}

function chainCallback(object, property, callback) {
    if (!object) return;
    if (property in object) {
        const orig = object[property];
        object[property] = function () {
            const r = orig.apply(this, arguments);
            callback.apply(this, arguments);
            return r;
        };
    } else {
        object[property] = callback;
    }
}

function addWheelPassthrough(element) {
    element.addEventListener(
        "wheel",
        (e) => {
            const gc = document.getElementById("graph-canvas");
            if (gc) {
                gc.dispatchEvent(new WheelEvent(e.type, e));
                e.preventDefault();
            }
        },
        { passive: false }
    );
}

function getGraphNodes(graph) {
    if (!graph) return [];
    return graph._nodes || graph.nodes || [];
}

function findNodeByQualifiedId(rootGraph, qid) {
    if (!rootGraph || qid == null) return null;
    const parts = String(qid).split(":");
    let graph = rootGraph;
    for (let i = 0; i < parts.length - 1; i++) {
        const parentId = parseInt(parts[i], 10);
        if (!Number.isFinite(parentId)) return null;
        const parentNode = graph?.getNodeById?.(parentId);
        if (!parentNode?.subgraph) return null;
        graph = parentNode.subgraph;
    }
    const leafId = parseInt(parts[parts.length - 1], 10);
    if (!Number.isFinite(leafId)) return null;
    return graph?.getNodeById?.(leafId) || null;
}

function findFirstPreviewNodeInSubgraph(subgraph) {
    if (!subgraph) return null;
    for (const n of getGraphNodes(subgraph)) {
        if (!n) continue;
        if (n._lvController) return n;
        if (n.type === TARGET_NODE_TYPE) return n;
        if (n.subgraph) {
            const nested = findFirstPreviewNodeInSubgraph(n.subgraph);
            if (nested) return nested;
        }
    }
    return null;
}

function el(tag, className, parent) {
    const e = document.createElement(tag);
    if (className) e.className = className;
    if (parent) parent.appendChild(e);
    return e;
}

function buildViewUrl(info) {
    const filename = encodeURIComponent(info.filename || "");
    const type = encodeURIComponent(info.type || "output");
    const subfolder = encodeURIComponent(info.subfolder || "");
    const url = `/view?filename=${filename}&type=${type}&subfolder=${subfolder}`;
    return typeof api.apiURL === "function" ? api.apiURL(url) : url;
}

// ============================================================================
// WebGL Luma Veil Shader — fixed 2048x2048 internal animation canvas with
// aspect-correct cover sampling and smooth transition to the original image.
// ============================================================================
const ANIM_SIZE = 2048;

const VS_SRC = `
  attribute vec2 a_pos;
  varying vec2 v_uv;
  void main() {
    v_uv = a_pos * 0.5 + 0.5;
    gl_Position = vec4(a_pos, 0.0, 1.0);
  }
`;

const FS_SRC = `
  precision highp float;
  varying vec2 v_uv;

  uniform vec2 u_res;
  uniform float u_time;
  uniform float u_reveal;
  uniform float u_hasImage;
  uniform float u_imgAspect;
  uniform float u_cardAspect;
  uniform sampler2D u_image;

  const float PI = 3.14159265359;
  const float CYCLE = 5.0;

  float hash(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
  }

  float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash(i);
    float b = hash(i + vec2(1.0, 0.0));
    float c = hash(i + vec2(0.0, 1.0));
    float d = hash(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
  }

  float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; i++) {
      v += a * noise(p);
      p *= 2.04;
      a *= 0.5;
    }
    return v;
  }

  float waveField(vec2 uv, float t) {
    vec2 u = uv - 0.5;
    float w = 2.0 * PI * mod(t, CYCLE) / CYCLE;

    vec2 warp = vec2(
      0.13 * sin(u.y * 4.2 + w) + 0.07 * cos(u.x * 3.6 - 2.0 * w),
      0.13 * cos(u.x * 4.0 - w) + 0.07 * sin(u.y * 3.4 + 2.0 * w)
    );
    vec2 p = u + warp;

    float d1 = cos((p.x * 0.72 + p.y * 0.69) * 4.6 - w + 0.35 * sin(p.x * 2.8 - p.y * 2.4));
    float d2 = cos((p.x * 0.68 - p.y * 0.73) * 4.2 - 2.0 * w + 0.30 * cos(p.x * 2.6 + p.y * 2.9));

    float mixK = 0.5 + 0.5 * cos(w - 0.4);
    float raw = mix(d2, d1, mixK) + 0.20 * (d1 * d2);

    float s = 0.5 + 0.5 * (exp(2.9 * raw) - 1.0) / (exp(2.9 * raw) + 1.0);
    return pow(clamp(s, 0.0, 1.0), 1.35);
  }

  // Exact -19 deg rotated hexagonal dot lattice scaled to the 2048x2048 canvas
  float hexDot(vec2 pxCoord) {
    float pitch = max(u_res.x, 1.0) / 76.5;
    float ang = radians(-19.0);
    float ca = cos(ang);
    float sa = sin(ang);
    vec2 r = vec2(
      pxCoord.x * ca - pxCoord.y * sa,
      pxCoord.x * sa + pxCoord.y * ca
    ) / pitch;

    float s3 = 1.7320508;
    vec2 g1 = vec2(r.x - floor(r.x + 0.5), (r.y / s3 - floor(r.y / s3 + 0.5)) * s3);
    float d1 = length(g1);

    vec2 r2 = r - vec2(0.5, 0.5 * s3);
    vec2 g2 = vec2(r2.x - floor(r2.x + 0.5), (r2.y / s3 - floor(r2.y / s3 + 0.5)) * s3);
    float d2 = length(g2);

    float d = min(d1, d2);
    return exp(-(d * d) / (2.0 * 0.245 * 0.245));
  }

  float sdRoundedBox(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + r;
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
  }

  // Seam-free rounded-corner + proportional 24/666 perimeter feather in 2048x2048 space
  float edgeFeatherMask(vec2 uv, float revealT) {
    float ease = revealT * revealT * (3.0 - 2.0 * revealT);
    float r = mix(94.0 / 666.0, 22.0 / 666.0, ease);
    float feather = mix(24.0 / 666.0, 0.0025, smoothstep(0.65, 1.0, revealT));
    float d = sdRoundedBox(uv - 0.5, vec2(0.5), r);
    return 1.0 - smoothstep(-feather, 0.0, d);
  }

  // Cover-fit UV so the image never stretches while the card morphs 1:1 -> original aspect
  vec2 coverUv(vec2 uv, float imgAspect, float cardAspect) {
    vec2 outUv = uv - 0.5;
    if (cardAspect > imgAspect) {
      outUv.y *= imgAspect / max(cardAspect, 0.001);
    } else {
      outUv.x *= cardAspect / max(imgAspect, 0.001);
    }
    return clamp(outUv + 0.5, 0.0, 1.0);
  }

  void main() {
    vec2 uv = vec2(v_uv.x, 1.0 - v_uv.y);
    vec2 px = uv * u_res;
    float edgeAlpha = edgeFeatherMask(uv, clamp(u_reveal, 0.0, 1.0));

    float eps = 2.0 / max(u_res.x, 1.0);
    float h0 = waveField(uv, u_time);
    float hx = (waveField(uv + vec2(eps, 0.0), u_time) - waveField(uv - vec2(eps, 0.0), u_time)) / (2.0 * eps);
    float hy = (waveField(uv + vec2(0.0, eps), u_time) - waveField(uv - vec2(0.0, eps), u_time)) / (2.0 * eps);

    vec2 u = uv - 0.5;
    float wPhase = 2.0 * PI * mod(u_time, CYCLE) / CYCLE;
    vec2 swirl = vec2(
      cos(h0 * 3.1 + u.y * 4.5 + wPhase),
      sin(h0 * 3.1 + u.x * 4.5 - wPhase)
    ) * (0.95 * h0);

    // Scale optical dispersion cleanly from 666px reference to 2048x2048
    float dispScale = max(u_res.x, 1.0) / 666.0;
    vec2 disp = (vec2(hx, hy) * 0.72 + u * 2.4 + swirl * 1.15) * dispScale;

    float dotR = hexDot(px + disp);
    float dotG = hexDot(px);
    float dotB = hexDot(px - disp);

    float wR = waveField(uv + disp * (0.0075 / dispScale), u_time);
    float wG = h0;
    float wB = waveField(uv - disp * (0.0075 / dispScale), u_time);

    float bg = 0.088;
    vec3 veilColor = vec3(
      bg + wR * (0.27 + 0.36 * dotR) + 0.025 * dotR,
      bg + wG * (0.27 + 0.36 * dotG) + 0.025 * dotG,
      bg + wB * (0.27 + 0.36 * dotB) + 0.025 * dotB
    );

    if (u_reveal <= 0.001 || u_hasImage < 0.5) {
      gl_FragColor = vec4(veilColor * edgeAlpha, edgeAlpha);
      return;
    }

    vec2 imgUv = coverUv(uv, u_imgAspect, u_cardAspect);
    vec3 img = texture2D(u_image, imgUv).rgb;
    float luma = dot(img, vec3(0.299, 0.587, 0.114));

    float radialDist = length((uv - vec2(0.43, 0.50)) * vec2(0.95, 0.85));
    float orgNoise = fbm(uv * 5.2 + vec2(0.0, 0.8));
    float metric = luma * 0.56 + (1.0 - clamp(radialDist, 0.0, 1.0)) * 0.36 + orgNoise * 0.16;

    float p = clamp(u_reveal, 0.0, 1.0);
    float ease = p * p * (3.0 - 2.0 * p);
    float threshold = mix(1.16, -0.20, ease);
    float dist = metric - threshold;

    float revealed = smoothstep(-0.10, 0.10, dist);
    float band = exp(-(dist * dist) / 0.011);
    float fadeOut = 1.0 - smoothstep(0.76, 1.0, p);

    float veilMask = clamp((1.0 - revealed) * 0.72 + band * 1.15, 0.0, 1.0) * fadeOut;
    vec3 shimmerDots = vec3(dotR * 0.98 + 0.04, dotG * 0.97 + 0.04, dotB * 0.95 + 0.05);

    vec3 baseMixed = mix(veilColor * (1.0 - 0.35 * ease), img, revealed);
    vec3 bloomGlow = vec3(1.0, 0.91, 0.80) * band * 0.68 * fadeOut;
    vec3 finalCol = baseMixed + bloomGlow + shimmerDots * veilMask * (0.28 + 0.42 * band);

    finalCol = mix(finalCol, img, smoothstep(0.86, 1.0, p));
    finalCol = clamp(finalCol, 0.0, 1.0);

    gl_FragColor = vec4(finalCol * edgeAlpha, edgeAlpha);
  }
`;

function createLumaVeilGL(canvas) {
    const gl = canvas.getContext("webgl", {
        alpha: true,
        premultipliedAlpha: true,
        antialias: true,
        preserveDrawingBuffer: true,
    });
    if (!gl) return null;

    function compile(type, src) {
        const s = gl.createShader(type);
        gl.shaderSource(s, src);
        gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
            console.warn("[LumaVeilPreview] shader compile failed:", gl.getShaderInfoLog(s));
            return null;
        }
        return s;
    }

    const vs = compile(gl.VERTEX_SHADER, VS_SRC);
    const fs = compile(gl.FRAGMENT_SHADER, FS_SRC);
    if (!vs || !fs) return null;

    const program = gl.createProgram();
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
        console.warn("[LumaVeilPreview] program link failed:", gl.getProgramInfoLog(program));
        return null;
    }
    gl.useProgram(program);

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);

    const posLoc = gl.getAttribLocation(program, "a_pos");
    gl.enableVertexAttribArray(posLoc);
    gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);

    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

    const maxSize = gl.getParameter(gl.MAX_RENDERBUFFER_SIZE) || ANIM_SIZE;
    const renderDim = Math.min(ANIM_SIZE, maxSize);
    canvas.width = renderDim;
    canvas.height = renderDim;

    const uniforms = {
        u_res: gl.getUniformLocation(program, "u_res"),
        u_time: gl.getUniformLocation(program, "u_time"),
        u_reveal: gl.getUniformLocation(program, "u_reveal"),
        u_hasImage: gl.getUniformLocation(program, "u_hasImage"),
        u_imgAspect: gl.getUniformLocation(program, "u_imgAspect"),
        u_cardAspect: gl.getUniformLocation(program, "u_cardAspect"),
        u_image: gl.getUniformLocation(program, "u_image"),
    };
    gl.uniform1f(uniforms.u_imgAspect, 1.0);
    gl.uniform1f(uniforms.u_cardAspect, 1.0);

    return {
        gl,
        program,
        tex,
        uniforms,
        renderDim,
        clear() {
            gl.clearColor(0, 0, 0, 0);
            gl.clear(gl.COLOR_BUFFER_BIT);
        },
        setImage(img) {
            gl.useProgram(program);
            gl.bindTexture(gl.TEXTURE_2D, tex);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
            gl.uniform1f(uniforms.u_hasImage, 1.0);
            const aspect = (img.naturalWidth || 1) / Math.max(1, img.naturalHeight || 1);
            gl.uniform1f(uniforms.u_imgAspect, aspect);
        },
        render(timeSec, revealT, cardAspect = 1.0) {
            if (canvas.width !== renderDim || canvas.height !== renderDim) {
                canvas.width = renderDim;
                canvas.height = renderDim;
            }
            gl.useProgram(program);
            gl.viewport(0, 0, canvas.width, canvas.height);
            gl.clearColor(0, 0, 0, 0);
            gl.clear(gl.COLOR_BUFFER_BIT);
            gl.uniform2f(uniforms.u_res, canvas.width, canvas.height);
            gl.uniform1f(uniforms.u_time, timeSec);
            gl.uniform1f(uniforms.u_reveal, revealT);
            gl.uniform1f(uniforms.u_cardAspect, Math.max(0.25, Math.min(4.0, cardAspect || 1.0)));
            gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        },
    };
}

// ============================================================================
// Reusable View (mounted on inner node AND mirrored onto outer SubgraphNodes)
// Only the view in the currently active canvas graph runs WebGL rAF!
// ============================================================================
function createLumaVeilView(hostNode, ctrl, { isOuter = false } = {}) {
    ensureStyles();

    const root = el("div", isOuter ? "lv-pov-root lv-pov-outer" : "lv-pov-root");
    const stage = el("div", "lv-pov-stage", root);
    const card = el("div", "lv-pov-card", stage);
    const loader = el("div", "lv-pov-loader", card);

    const canvas = el("canvas", "lv-pov-canvas", loader);

    // Pure CSS fallback (used only if WebGL is unavailable)
    const pureCss = el("div", "lv-pov-pure-css", loader);
    el("div", "lv-pov-pure-mist", pureCss);
    el("div", "lv-pov-dots-ambient", pureCss);
    el("div", "lv-pov-dots-ch lv-pov-dots-r", pureCss);
    el("div", "lv-pov-dots-ch lv-pov-dots-g", pureCss);
    el("div", "lv-pov-dots-ch lv-pov-dots-b", pureCss);
    el("div", "lv-pov-pure-bloom", loader);
    el("div", "lv-pov-pure-reveal-dots", loader);

    const finalImg = el("img", "lv-pov-img", loader);
    finalImg.draggable = false;

    const idleBadge = el("div", "lv-pov-idle-badge", card);
    idleBadge.textContent = "Luma Veil Preview";

    // Hover-only replay pill inside the stage
    const floatActions = el("div", "lv-pov-float-actions", stage);
    const replayBtn = el("button", "lv-pov-btn", floatActions);
    replayBtn.type = "button";
    replayBtn.textContent = "↻";
    replayBtn.title = "Replay Luma Veil reveal";

    const progressRail = el("div", "lv-pov-progress-rail", stage);
    const progressFill = el("div", "lv-pov-progress-fill", progressRail);

    // Compact bottom bar: filename prefix + Save Image button
    const saveBar = el("div", "lv-pov-save-bar", root);
    const prefixInput = el("input", "lv-pov-prefix-input", saveBar);
    prefixInput.type = "text";
    prefixInput.placeholder = "filename prefix…";
    prefixInput.value = ctrl.prefix;
    prefixInput.addEventListener("mousedown", (e) => e.stopPropagation());
    prefixInput.addEventListener("keydown", (e) => e.stopPropagation());
    prefixInput.addEventListener("input", () => {
        ctrl.setPrefix(prefixInput.value, view);
    });

    const saveBtn = el("button", "lv-pov-save-btn", saveBar);
    saveBtn.type = "button";
    saveBtn.textContent = "Save Image";
    saveBtn.title = "Save original full-resolution PNG to ComfyUI output folder";
    saveBtn.disabled = !ctrl.hasRevealedImage;

    const glCtx = createLumaVeilGL(canvas);
    const currentMode = glCtx ? "webgl" : "css";
    root.setAttribute("data-mode", currentMode);

    let rafId = null;
    let cssRevealTimer = null;
    let saveResetTimer = null;
    let clearAfterFadeTimer = null;

    function isHostVisible() {
        const activeGraph = app.canvas?.graph;
        if (!activeGraph) return !isOuter;
        return hostNode.graph === activeGraph;
    }

    function currentCardAspect() {
        const cw = card.clientWidth || 1;
        const ch = card.clientHeight || 1;
        return Math.max(0.25, Math.min(4.0, cw / Math.max(1, ch)));
    }

    function fitCard() {
        const sw = Math.max(80, stage.clientWidth - 12);
        const sh = Math.max(80, stage.clientHeight - 12);
        // Always keep exact 1:1 (2048x2048) animation size during idle/loading,
        // then smoothly morph to the original image's aspect ratio on reveal/complete.
        const useSquare = ctrl.phase === "idle" || ctrl.phase === "loading";
        const aspect = useSquare ? 1.0 : Math.max(0.25, Math.min(4.0, ctrl.targetAspect || 1.0));
        let cw = sw;
        let ch = cw / aspect;
        if (ch > sh) {
            ch = sh;
            cw = ch * aspect;
        }
        card.style.width = `${Math.round(cw)}px`;
        card.style.height = `${Math.round(ch)}px`;
    }

    function stopRaf() {
        if (rafId != null) {
            cancelAnimationFrame(rafId);
            rafId = null;
        }
    }

    function startRaf() {
        if (rafId != null || !glCtx || currentMode !== "webgl") return;
        if (!isHostVisible()) return;
        if (ctrl.phase !== "loading" && ctrl.phase !== "revealing") return;
        const tick = (now) => {
            rafId = null;
            if (currentMode !== "webgl" || !isHostVisible()) return;
            if (ctrl.phase === "revealing") {
                const p = Math.min(1, (now - ctrl.revealStartMs) / Math.max(200, ctrl.revealDurationMs));
                ctrl.revealProgress = p;
                glCtx.render(now * 0.001, p, currentCardAspect());
                if (p >= 1) {
                    ctrl.setPhase("complete");
                    return;
                }
                rafId = requestAnimationFrame(tick);
            } else if (ctrl.phase === "loading") {
                glCtx.render(now * 0.001, 0.0, 1.0);
                rafId = requestAnimationFrame(tick);
            }
        };
        rafId = requestAnimationFrame(tick);
    }

    const ro = new ResizeObserver(() => {
        fitCard();
        if (isHostVisible() && (ctrl.phase === "loading" || ctrl.phase === "revealing") && glCtx && currentMode === "webgl") {
            glCtx.render(performance.now() * 0.001, ctrl.revealProgress, currentCardAspect());
        }
    });
    ro.observe(stage);

    replayBtn.addEventListener("mousedown", (e) => e.stopPropagation());
    replayBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        ctrl.replay();
    });

    saveBtn.addEventListener("mousedown", (e) => e.stopPropagation());
    saveBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        ctrl.saveImage();
    });

    const view = {
        hostNode,
        root,
        isOuter,
        widget: null,
        syncPrefix(val) {
            if (prefixInput.value !== val) prefixInput.value = val;
        },
        syncProgress(pct) {
            progressFill.style.width = `${pct}%`;
        },
        syncImage() {
            if (ctrl.finalImgObj && glCtx) {
                try { glCtx.setImage(ctrl.finalImgObj); } catch {}
            }
            if (ctrl.lastFinalUrl && finalImg.src !== ctrl.lastFinalUrl) {
                finalImg.src = ctrl.lastFinalUrl;
            }
            saveBtn.disabled = !ctrl.hasRevealedImage;
            fitCard();
        },
        syncPhase(nextPhase) {
            root.setAttribute("data-state", nextPhase);
            root.style.setProperty("--lv-pov-dur", `${ctrl.revealDurationMs}ms`);
            if (cssRevealTimer) {
                clearTimeout(cssRevealTimer);
                cssRevealTimer = null;
            }
            if (clearAfterFadeTimer) {
                clearTimeout(clearAfterFadeTimer);
                clearAfterFadeTimer = null;
            }

            fitCard();

            if (nextPhase === "idle") {
                stopRaf();
                progressFill.style.width = "0%";
                if (glCtx) glCtx.clear();
            } else if (nextPhase === "loading") {
                progressFill.style.width = `${Math.max(2, ctrl.progressPct || 2)}%`;
                if (currentMode === "webgl" && isHostVisible()) startRaf();
                else stopRaf();
            } else if (nextPhase === "revealing") {
                progressFill.style.width = "100%";
                if (currentMode === "webgl" && glCtx) {
                    if (isHostVisible()) startRaf();
                    else stopRaf();
                } else if (isHostVisible()) {
                    cssRevealTimer = setTimeout(() => {
                        if (ctrl.phase === "revealing") ctrl.setPhase("complete");
                    }, ctrl.revealDurationMs + 40);
                }
            } else if (nextPhase === "complete") {
                stopRaf();
                progressFill.style.width = "100%";
                // Keep final rendered frame on canvas during the 550ms CSS cross-fade,
                // then clear WebGL buffer cleanly once the crisp original <img> is at opacity 1.
                if (glCtx) {
                    clearAfterFadeTimer = setTimeout(() => {
                        if (ctrl.phase === "complete") glCtx.clear();
                    }, 600);
                }
            }
        },
        flashSaved(label, title) {
            if (saveResetTimer) clearTimeout(saveResetTimer);
            saveBtn.textContent = label;
            if (title) saveBtn.title = title;
            saveBtn.classList.add("lv-pov-saved");
            saveResetTimer = setTimeout(() => {
                saveBtn.textContent = "Save Image";
                saveBtn.title = "Save original full-resolution PNG to ComfyUI output folder";
                saveBtn.classList.remove("lv-pov-saved");
            }, 1800);
        },
        refreshVisibility() {
            if (isHostVisible() && (ctrl.phase === "loading" || ctrl.phase === "revealing")) {
                if (currentMode === "webgl") startRaf();
            } else {
                stopRaf();
            }
        },
        destroy() {
            stopRaf();
            if (cssRevealTimer) clearTimeout(cssRevealTimer);
            if (saveResetTimer) clearTimeout(saveResetTimer);
            if (clearAfterFadeTimer) clearTimeout(clearAfterFadeTimer);
            ro.disconnect();
        },
    };

    addWheelPassthrough(root);
    const widget = hostNode.addDOMWidget("luma_veil_preview", "luma_veil", root, {
        serialize: false,
        getMinHeight: () => (isOuter ? 280 : 240),
        hideOnZoom: false,
    });
    view.widget = widget;

    if (isOuter) {
        hostNode.size = hostNode.size || [340, 480];
        const minW = Math.max(hostNode.size[0], 340);
        const computed = typeof hostNode.computeSize === "function" ? hostNode.computeSize() : [minW, 520];
        hostNode.setSize([minW, Math.max(hostNode.size[1], computed[1], 480)]);
    } else {
        hostNode.setSize([Math.max(hostNode.size?.[0] ?? 320, 320), Math.max(hostNode.size?.[1] ?? 360, 360)]);
    }

    // Apply current shared state immediately (crucial when mounting onto an already-rendered subgraph!)
    view.syncImage();
    view.syncPhase(ctrl.phase);
    return view;
}

// ============================================================================
// Shared Controller (1 per LumaVeilPreviewOverride node, shared with outer SubgraphNodes)
// ============================================================================
function createLumaVeilController(sourceNode) {
    sourceNode.properties = sourceNode.properties || {};

    const ctrl = {
        sourceNode,
        views: new Set(),
        phase: "idle", // idle | loading | revealing | complete
        waitingForExecuted: false,
        loadingFinalImage: false,
        revealStartMs: 0,
        revealDurationMs: 1280,
        revealProgress: 0,
        progressPct: 0,
        targetAspect: 1.0,
        hasRevealedImage: false,
        lastFinalUrl: null,
        lastImageInfo: null,
        lastFilename: "LumaVeil.png",
        finalImgObj: null,
        prefix: typeof sourceNode.properties.lvPrefix === "string" ? sourceNode.properties.lvPrefix : "LumaVeil",
        fallbackRevealTimer: null,

        attachView(hostNode, opts) {
            const view = createLumaVeilView(hostNode, ctrl, opts);
            ctrl.views.add(view);
            return view;
        },

        detachView(view) {
            if (!view) return;
            ctrl.views.delete(view);
            view.destroy();
        },

        setPrefix(val, originView = null) {
            ctrl.prefix = val;
            sourceNode.properties.lvPrefix = val;
            for (const v of ctrl.views) {
                if (v !== originView) v.syncPrefix(val);
            }
        },

        setPhase(nextPhase) {
            ctrl.phase = nextPhase;
            if (ctrl.fallbackRevealTimer) {
                clearTimeout(ctrl.fallbackRevealTimer);
                ctrl.fallbackRevealTimer = null;
            }
            if (nextPhase === "idle") {
                ctrl.waitingForExecuted = false;
                ctrl.loadingFinalImage = false;
                ctrl.revealProgress = 0;
                ctrl.progressPct = 0;
            } else if (nextPhase === "loading") {
                ctrl.loadingFinalImage = false;
                ctrl.revealProgress = 0;
                ctrl.progressPct = 2;
            } else if (nextPhase === "revealing") {
                ctrl.waitingForExecuted = false;
                ctrl.loadingFinalImage = false;
                ctrl.revealStartMs = performance.now();
                ctrl.revealProgress = 0;
                ctrl.progressPct = 100;
                // Safety fallback if the active view is hidden inside another graph during reveal
                ctrl.fallbackRevealTimer = setTimeout(() => {
                    if (ctrl.phase === "revealing") ctrl.setPhase("complete");
                }, ctrl.revealDurationMs + 180);
            } else if (nextPhase === "complete") {
                ctrl.waitingForExecuted = false;
                ctrl.loadingFinalImage = false;
                ctrl.revealProgress = 1;
                ctrl.progressPct = 100;
            }
            for (const v of ctrl.views) v.syncPhase(nextPhase);
        },

        revealFromUrl(url, filename, info = null) {
            ctrl.loadingFinalImage = true;
            const imgObj = new Image();
            imgObj.onload = () => {
                if (imgObj.naturalWidth && imgObj.naturalHeight) {
                    ctrl.targetAspect = imgObj.naturalWidth / imgObj.naturalHeight;
                }
                ctrl.lastFinalUrl = url;
                ctrl.lastImageInfo = info;
                ctrl.lastFilename = filename || "LumaVeil.png";
                ctrl.finalImgObj = imgObj;
                ctrl.hasRevealedImage = true;
                for (const v of ctrl.views) v.syncImage();
                ctrl.setPhase("revealing");
            };
            imgObj.onerror = () => {
                ctrl.loadingFinalImage = false;
                if (ctrl.phase === "loading") ctrl.setPhase(ctrl.hasRevealedImage ? "complete" : "idle");
            };
            imgObj.src = url;
        },

        replay() {
            if (!ctrl.hasRevealedImage) return;
            ctrl.setPhase("revealing");
        },

        async saveImage() {
            if (!ctrl.lastFinalUrl) return;
            const prefix = (ctrl.prefix || "LumaVeil").trim() || "LumaVeil";
            ctrl.setPrefix(prefix);
            const notify = (label, title) => {
                for (const v of ctrl.views) v.flashSaved(label, title);
            };

            if (ctrl.lastImageInfo?.filename) {
                try {
                    const url = typeof api.apiURL === "function"
                        ? api.apiURL("/luma_veil/save_output")
                        : "/luma_veil/save_output";
                    const res = await fetch(url, {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({
                            filename: ctrl.lastImageInfo.filename,
                            subfolder: ctrl.lastImageInfo.subfolder || "",
                            type: ctrl.lastImageInfo.type || "temp",
                            prefix,
                        }),
                    });
                    const data = await res.json();
                    if (res.ok && data?.ok) {
                        notify("Saved!", `Saved to output: ${data.filename}`);
                        return;
                    }
                } catch {
                    // Fallback to direct download below
                }
            }

            try {
                const res = await fetch(ctrl.lastFinalUrl);
                const blob = await res.blob();
                const objUrl = URL.createObjectURL(blob);
                const a = document.createElement("a");
                a.href = objUrl;
                a.download = `${prefix}.png`;
                document.body.appendChild(a);
                a.click();
                a.remove();
                setTimeout(() => URL.revokeObjectURL(objUrl), 2000);
                notify("Downloaded");
            } catch {
                const a = document.createElement("a");
                a.href = ctrl.lastFinalUrl;
                a.download = ctrl.lastFilename || `${prefix}.png`;
                a.click();
            }
        },

        handleEvent(data) {
            try {
                if (Number.isFinite(data.reveal_duration_ms)) {
                    ctrl.revealDurationMs = Math.max(200, data.reveal_duration_ms);
                }
                if (data.w && data.h) {
                    ctrl.targetAspect = data.w / data.h;
                    if (ctrl.phase !== "loading" && ctrl.phase !== "idle") {
                        for (const v of ctrl.views) v.syncImage();
                    }
                }

                if (data.phase === "loading") {
                    ctrl.waitingForExecuted = !!data.expect_executed;
                    ctrl.setPhase("loading");
                    return;
                }

                if (data.phase === "progress") {
                    if (data.total > 0 && ctrl.phase === "loading") {
                        ctrl.progressPct = Math.max(2, Math.min(96, ((data.step || 0) / data.total) * 96));
                        for (const v of ctrl.views) v.syncProgress(ctrl.progressPct);
                    }
                    return;
                }

                if (data.phase === "reveal_file" && data.image_info) {
                    ctrl.revealFromUrl(buildViewUrl(data.image_info), data.image_info.filename, data.image_info);
                    return;
                }

                if (data.phase === "idle") {
                    ctrl.setPhase(ctrl.hasRevealedImage ? "complete" : "idle");
                }
            } catch (err) {
                console.warn("[LumaVeilPreview] event handling failed:", err);
            }
        },

        destroy() {
            if (ctrl.fallbackRevealTimer) clearTimeout(ctrl.fallbackRevealTimer);
            for (const v of Array.from(ctrl.views)) ctrl.detachView(v);
        },
    };

    const onExecuted = (e) => {
        if (!ctrl.waitingForExecuted || ctrl.phase !== "loading") return;
        const imgs = e?.detail?.output?.images;
        if (!Array.isArray(imgs) || imgs.length === 0) return;
        const imgInfo = imgs[0];
        if (!imgInfo?.filename) return;
        ctrl.waitingForExecuted = false;
        ctrl.revealFromUrl(buildViewUrl(imgInfo), imgInfo.filename, imgInfo);
    };

    const onTaskEnd = () => {
        if (ctrl.phase === "loading" && !ctrl.loadingFinalImage) {
            ctrl.setPhase(ctrl.hasRevealedImage ? "complete" : "idle");
        }
    };

    api.addEventListener("executed", onExecuted);
    api.addEventListener("execution_success", onTaskEnd);
    api.addEventListener("execution_error", onTaskEnd);
    api.addEventListener("execution_interrupted", onTaskEnd);

    ctrl._unbindApi = () => {
        api.removeEventListener("executed", onExecuted);
        api.removeEventListener("execution_success", onTaskEnd);
        api.removeEventListener("execution_error", onTaskEnd);
        api.removeEventListener("execution_interrupted", onTaskEnd);
    };

    return ctrl;
}

// ============================================================================
// Subgraph Mirror Sync (auto-shows preview + Save Image bar on outer SubgraphNode)
// ============================================================================
const activeControllers = new Set();
let lastActiveGraph = null;

function ensureOuterMirror(subgraphNode, ctrl) {
    if (!subgraphNode || !ctrl) return;
    if (subgraphNode._lvMirrorView && subgraphNode._lvMirrorCtrl === ctrl) {
        subgraphNode._lvMirrorView.refreshVisibility();
        return;
    }
    if (subgraphNode._lvMirrorView) {
        subgraphNode._lvMirrorCtrl?.detachView?.(subgraphNode._lvMirrorView);
        const wIdx = subgraphNode.widgets?.indexOf?.(subgraphNode._lvMirrorView.widget);
        if (wIdx >= 0) subgraphNode.widgets.splice(wIdx, 1);
        subgraphNode._lvMirrorView = null;
        subgraphNode._lvMirrorCtrl = null;
    }

    const view = ctrl.attachView(subgraphNode, { isOuter: true });
    subgraphNode._lvMirrorView = view;
    subgraphNode._lvMirrorCtrl = ctrl;

    // Expose handler directly on the outer SubgraphNode too for display_node_id routing
    subgraphNode._lumaVeilHandler = (data) => ctrl.handleEvent(data);

    if (!subgraphNode._lvMirrorCleanedHook) {
        subgraphNode._lvMirrorCleanedHook = true;
        chainCallback(subgraphNode, "onRemoved", function () {
            if (this._lvMirrorView) {
                this._lvMirrorCtrl?.detachView?.(this._lvMirrorView);
                this._lvMirrorView = null;
                this._lvMirrorCtrl = null;
            }
            this._lumaVeilHandler = null;
        });
    }
}

function syncSubgraphsRecursive(graph) {
    if (!graph) return;
    for (const node of getGraphNodes(graph)) {
        if (!node || !node.subgraph) continue;
        // Walk deeper first so nested subgraphs mirror cleanly upward
        syncSubgraphsRecursive(node.subgraph);
        const inner = findFirstPreviewNodeInSubgraph(node.subgraph);
        if (inner?._lvController) {
            ensureOuterMirror(node, inner._lvController);
        } else if (node._lvMirrorView) {
            node._lvMirrorCtrl?.detachView?.(node._lvMirrorView);
            const wIdx = node.widgets?.indexOf?.(node._lvMirrorView.widget);
            if (wIdx >= 0) node.widgets.splice(wIdx, 1);
            node._lvMirrorView = null;
            node._lvMirrorCtrl = null;
            node._lumaVeilHandler = null;
            node.setDirtyCanvas?.(true, true);
        }
    }
}

function syncAllVisibility() {
    for (const ctrl of activeControllers) {
        for (const v of ctrl.views) v.refreshVisibility();
    }
}

// Lightweight sync catches "Convert to Subgraph", workflow load, and entering/exiting subgraphs
setInterval(() => {
    if (!app?.graph) return;
    syncSubgraphsRecursive(app.graph);
    const curGraph = app.canvas?.graph || app.graph;
    if (curGraph !== lastActiveGraph) {
        lastActiveGraph = curGraph;
        syncAllVisibility();
    }
}, 1000);

// Event routing handles inner qualified IDs ("12:5"), outer display_node_id ("12"), and nested subgraphs
api.addEventListener("luma_veil_preview", (e) => {
    const data = e.detail;
    if (!data) return;
    const seen = new Set();
    const dispatch = (node) => {
        if (!node) return;
        let ctrl = node._lvController || node._lvMirrorCtrl || null;
        if (!ctrl && node.subgraph) {
            const inner = findFirstPreviewNodeInSubgraph(node.subgraph);
            ctrl = inner?._lvController || null;
        }
        if (ctrl && !seen.has(ctrl)) {
            seen.add(ctrl);
            ctrl.handleEvent(data);
        } else if (node._lumaVeilHandler && !seen.has(node._lumaVeilHandler)) {
            seen.add(node._lumaVeilHandler);
            node._lumaVeilHandler(data);
        }
    };
    if (data.node_id != null) dispatch(findNodeByQualifiedId(app.graph, data.node_id));
    if (data.display_node_id != null && data.display_node_id !== data.node_id) {
        dispatch(findNodeByQualifiedId(app.graph, data.display_node_id));
    }
});

app.registerExtension({
    name: "LumaVeil.PreviewOverride",
    afterConfigureGraph() {
        setTimeout(() => syncSubgraphsRecursive(app.graph), 50);
    },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== TARGET_NODE_TYPE) return;

        chainCallback(nodeType.prototype, "onNodeCreated", function () {
            ensureStyles();
            const node = this;

            const ctrl = createLumaVeilController(node);
            node._lvController = ctrl;
            node._lumaVeilHandler = (data) => ctrl.handleEvent(data);
            activeControllers.add(ctrl);

            const innerView = ctrl.attachView(node, { isOuter: false });

            function pruneStaleSlots() {
                if (Array.isArray(node.inputs)) {
                    let changed = false;
                    for (let i = node.inputs.length - 1; i >= 0; i--) {
                        const inp = node.inputs[i];
                        if (inp && !ALLOWED_INPUTS.has(inp.name)) {
                            node.removeInput(i);
                            changed = true;
                        }
                    }
                    if (changed) node.setDirtyCanvas?.(true, true);
                }
                if (Array.isArray(node.widgets)) {
                    for (let i = node.widgets.length - 1; i >= 0; i--) {
                        const w = node.widgets[i];
                        if (w && w.name !== "luma_veil_preview") {
                            node.widgets.splice(i, 1);
                        }
                    }
                }
            }

            chainCallback(node, "onConfigure", function () {
                if (typeof node.properties?.lvPrefix === "string") {
                    ctrl.setPrefix(node.properties.lvPrefix);
                }
                pruneStaleSlots();
                setTimeout(() => syncSubgraphsRecursive(app.graph), 50);
            });
            chainCallback(node, "onAdded", function () {
                setTimeout(() => syncSubgraphsRecursive(app.graph), 50);
            });
            setTimeout(() => {
                pruneStaleSlots();
                syncSubgraphsRecursive(app.graph);
            }, 0);

            chainCallback(node, "onRemoved", function () {
                activeControllers.delete(ctrl);
                ctrl._unbindApi?.();
                ctrl.destroy();
                node._lvController = null;
                node._lumaVeilHandler = null;
            });

            // Keep reference clean
            node._lvInnerView = innerView;
        });
    },
});
