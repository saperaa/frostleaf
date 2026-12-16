import { useEffect, useRef } from 'react';

interface FreezingLeafCanvasProps {
  frostLevel: number;
  theme: 'dark' | 'light';
  reducedMotion: boolean;
  onWebglFailed?: () => void;
}

const VERT_SRC = `
attribute vec2 aPos;
varying vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`;

const FRAG_SRC = `
precision highp float;
varying vec2 vUv;

uniform vec2 uResolution;
uniform float uTime;
uniform float uFrost;
uniform float uLight;
uniform vec2 uPointer;

float hash21(vec2 p) {
  p = fract(p * vec2(234.34, 435.345));
  p += dot(p, p + 34.23);
  return fract(p.x * p.y);
}

vec2 hash22(vec2 p) {
  float n = sin(dot(p, vec2(41.0, 289.0)));
  return fract(vec2(262144.0, 32768.0) * n);
}

float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
  for (int i = 0; i < 4; i++) {
    v += a * noise(p);
    p = rot * p * 2.04 + vec2(1.7, 9.2);
    a *= 0.5;
  }
  return v;
}

// Voronoi edge distance for frost crystal facets
float voronoiEdge(vec2 p) {
  vec2 n = floor(p);
  vec2 f = fract(p);
  float md1 = 8.0;
  float md2 = 8.0;
  for (int j = -1; j <= 1; j++) {
    for (int i = -1; i <= 1; i++) {
      vec2 g = vec2(float(i), float(j));
      vec2 o = hash22(n + g);
      vec2 r = g + o - f;
      float d = dot(r, r);
      if (d < md1) {
        md2 = md1;
        md1 = d;
      } else if (d < md2) {
        md2 = d;
      }
    }
  }
  return sqrt(md2) - sqrt(md1);
}

// Botanical lanceolate-ovate leaf silhouette & coordinates
// Returns: x = signed distance inside (<0 inside), y = normalized axial coord [0, 1], z = normalized lateral coord [-1, 1]
vec3 leafShape(vec2 p) {
  // Subtle organic curve along midrib
  p.x += 0.06 * sin(p.y * 2.6 + 0.3) * (1.0 - p.y * 0.25);

  float t = clamp((p.y + 0.68) / 1.38, 0.0, 1.0);
  // Natural leaf width envelope: full lower-mid belly, gracefully tapered acuminate tip
  float env = pow(sin(3.14159265 * pow(t, 0.78)), 0.82) * 0.44;
  // Subtle serrated leaf margin
  float serration = 0.0085 * sin(t * 42.0) * smoothstep(0.12, 0.3, t) * smoothstep(0.96, 0.72, t);
  float halfW = max(0.001, env + serration);

  float dSide = abs(p.x) - halfW;
  float dEnds = max(-p.y - 0.68, p.y - 0.70);
  float dBlade = max(dSide, dEnds);

  // Delicate petiole stem at base
  float stemX = abs(p.x - 0.015 * sin((p.y + 0.68) * 6.0)) - mix(0.011, 0.019, smoothstep(-0.92, -0.64, p.y));
  float stemY = max(-p.y - 0.94, p.y + 0.62);
  float dStem = max(stemX, stemY);

  float d = min(dBlade, dStem);
  float lat = p.x / max(0.02, halfW);
  return vec3(d, t, lat);
}

void main() {
  vec2 uv = vUv;
  float aspect = uResolution.x / max(1.0, uResolution.y);
  vec2 p = (uv - 0.5) * vec2(aspect, 1.0);

  // Position leaf on the right half on desktop, centered-upper on narrow screens
  float shiftX = aspect > 1.05 ? 0.34 * aspect * 0.60 : 0.04;
  vec2 lp = p - vec2(shiftX, -0.045);

  // Slight pointer parallax + gentle botanical angle
  lp += (uPointer - 0.5) * vec2(-0.025, 0.02);
  float ang = -0.32 + 0.022 * sin(uTime * 0.35);
  float c = cos(ang), s = sin(ang);
  lp = mat2(c, -s, s, c) * lp;
  lp *= (aspect > 1.05 ? 1.50 : 1.62);

  vec3 lf = leafShape(lp);
  float d = lf.x;
  float t = lf.y;
  float lat = lf.z;

  // Background atmosphere: subtle arctic aurora / botanical dark or crisp light rag
  vec3 bgDark = mix(vec3(0.023, 0.039, 0.063), vec3(0.035, 0.068, 0.105), smoothstep(0.9, 0.1, length(p - vec2(shiftX, 0.0))));
  vec3 bgLight = mix(vec3(0.957, 0.973, 0.969), vec3(0.895, 0.945, 0.942), smoothstep(1.0, 0.1, length(p - vec2(shiftX, 0.0))));
  vec3 bg = mix(bgDark, bgLight, uLight);

  // Soft ambient halo behind leaf (shifts from emerald to frost cyan as freeze grows)
  float halo = exp(-3.2 * max(0.0, d + 0.08));
  vec3 haloGreen = mix(vec3(0.04, 0.25, 0.16), vec3(0.68, 0.90, 0.80), uLight);
  vec3 haloFrost = mix(vec3(0.06, 0.22, 0.34), vec3(0.72, 0.88, 0.96), uLight);
  bg += mix(haloGreen, haloFrost, uFrost) * halo * mix(0.42, 0.22, uLight);

  // Early-out outside the leaf silhouette: skips heavy fBm and Voronoi crystal math on >75% of pixels!
  if (d > 0.025) {
    vec2 moteCell = p * 22.0 + vec2(0.0, -uTime * 0.08);
    vec2 mf = fract(moteCell) - 0.5;
    float mSeed = hash21(floor(moteCell));
    float mote = smoothstep(0.18, 0.0, length(mf)) * smoothstep(0.965, 0.995, mSeed) * uFrost * (1.0 - uLight * 0.7);
    gl_FragColor = vec4(bg + vec3(0.52, 0.84, 0.98) * mote * 0.55, 1.0);
    return;
  }

  float inside = smoothstep(0.008, -0.008, d);
  float edgeDist = clamp(-d * 3.8, 0.0, 1.0);

  // Leaf vascular network: central midrib + curved lateral veins + micro-venation
  float midribDist = abs(lp.x + 0.06 * sin(lp.y * 2.6 + 0.3) * (1.0 - lp.y * 0.25));
  float midribW = mix(0.013, 0.0022, pow(t, 0.75));
  float midrib = smoothstep(midribW * 1.9, midribW * 0.35, midribDist) * smoothstep(-0.92, -0.85, lp.y) * smoothstep(0.70, 0.62, lp.y);

  // Curved secondary lateral veins branching symmetrically from midrib
  float absX = abs(lp.x + 0.06 * sin(lp.y * 2.6 + 0.3) * (1.0 - lp.y * 0.25));
  float veinPhase = (t * 8.2 - pow(absX * 2.35, 0.92) * 2.15);
  float veinDist = abs(fract(veinPhase) - 0.5);
  float veinThickness = mix(0.065, 0.025, abs(lat));
  float lateralVeins = smoothstep(veinThickness, 0.008, veinDist)
    * smoothstep(0.06, 0.18, t)
    * smoothstep(0.95, 0.80, t)
    * smoothstep(1.02, 0.72, abs(lat));

  // Fine tertiary vein webbing
  float micro = smoothstep(0.09, 0.015, voronoiEdge(lp * 18.0 + vec2(0.0, t * 2.0)));
  float veins = clamp(midrib + lateralVeins * 0.82 + micro * 0.24, 0.0, 1.0);

  // Living leaf tissue shading
  float bladeTex = fbm(lp * 7.0);
  vec3 leafDeep = mix(vec3(0.032, 0.175, 0.120), vec3(0.055, 0.33, 0.205), uLight);
  vec3 leafRich = mix(vec3(0.075, 0.355, 0.240), vec3(0.11, 0.49, 0.31), uLight);
  vec3 veinGlow = mix(vec3(0.204, 0.827, 0.600), vec3(0.28, 0.86, 0.58), 0.5);

  float pulse = 0.86 + 0.14 * sin(uTime * 1.8 - t * 6.5);
  vec3 livingCol = mix(leafDeep, leafRich, clamp(0.35 + 0.5 * bladeTex + 0.25 * (1.0 - abs(lat)), 0.0, 1.0));
  livingCol = mix(livingCol, veinGlow, veins * (0.72 * pulse));
  livingCol += vec3(0.12, 0.45, 0.30) * midrib * 0.45;

  // Procedural dendritic frost crystallization
  vec2 warp = vec2(fbm(lp * 6.5 + 1.4), fbm(lp * 6.5 + 6.7));
  float dendriteNoise = fbm(lp * 13.5 + warp * 1.65);
  float crystalFacets = voronoiEdge(lp * 21.0 + warp * 0.9);
  float crystalNeedles = smoothstep(0.14, 0.01, crystalFacets);

  // Frost nucleates from the leaf margin and creeps inward along the veins
  float frostField = (1.0 - edgeDist) * 0.58 + dendriteNoise * 0.52 + lateralVeins * 0.16 - t * 0.08;
  float threshold = mix(1.38, -0.18, uFrost);
  float frostMask = smoothstep(threshold - 0.07, threshold + 0.07, frostField);

  // Sharp luminous crystallization front right where freeze is advancing
  float frostFront = smoothstep(0.11, 0.0, abs(frostField - threshold)) * smoothstep(0.01, 0.08, uFrost) * smoothstep(0.99, 0.92, uFrost);

  // Frozen crystalline tissue appearance
  vec3 frostBase = mix(vec3(0.13, 0.28, 0.40), vec3(0.68, 0.87, 0.96), uLight);
  vec3 frostIce = mix(vec3(0.56, 0.85, 0.99), vec3(0.12, 0.48, 0.72), uLight * 0.55);
  vec3 frostSparkle = vec3(0.90, 0.97, 1.00);

  // Specular ice glint shifting gently with pointer & time
  float glint = pow(max(0.0, 1.0 - crystalFacets * 2.8), 4.0) * (0.65 + 0.35 * sin(uTime * 1.3 + lp.x * 16.0 + lp.y * 12.0));
  vec3 frozenCol = mix(frostBase, frostIce, 0.45 + 0.45 * dendriteNoise);
  frozenCol = mix(frozenCol, frostSparkle, clamp(crystalNeedles * 0.58 + veins * 0.36 + glint * 0.5, 0.0, 1.0));

  // Composite living + frozen blade
  vec3 leafCol = mix(livingCol, frozenCol, frostMask);
  leafCol += vec3(0.55, 0.88, 1.00) * frostFront * (0.75 + 0.5 * crystalNeedles);

  // Crisp botanical rim highlight
  float rim = smoothstep(0.04, 0.0, abs(d)) * inside;
  leafCol += mix(vec3(0.20, 0.82, 0.60), vec3(0.60, 0.88, 1.0), frostMask) * rim * 0.42;

  vec3 col = mix(bg, leafCol, inside);
  gl_FragColor = vec4(col, 1.0);
}
`;

function compileShader(gl: WebGLRenderingContext, type: number, src: string): WebGLShader | null {
  const shader = gl.createShader(type);
  if (!shader) return null;
  gl.shaderSource(shader, src);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    gl.deleteShader(shader);
    return null;
  }
  return shader;
}

export default function FreezingLeafCanvas({
  frostLevel,
  theme,
  reducedMotion,
  onWebglFailed,
}: FreezingLeafCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const frostRef = useRef(frostLevel);
  const themeRef = useRef(theme);
  const pointerRef = useRef({ x: 0.5, y: 0.5 });

  frostRef.current = frostLevel;
  themeRef.current = theme;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const gl = canvas.getContext('webgl', {
      alpha: false,
      antialias: true,
      depth: false,
      stencil: false,
      powerPreference: 'high-performance',
      failIfMajorPerformanceCaveat: true,
    });

    if (!gl) {
      onWebglFailed?.();
      return;
    }

    const debugExt = gl.getExtension('WEBGL_debug_renderer_info');
    const unmasked = debugExt
      ? String(gl.getParameter(debugExt.UNMASKED_RENDERER_WEBGL) || '')
      : '';
    const rendererStr = `${String(gl.getParameter(gl.RENDERER) || '')} ${unmasked}`;
    if (/swiftshader|llvmpipe|software|mesa/i.test(rendererStr)) {
      onWebglFailed?.();
      return;
    }

    const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
    if (!vs || !fs) {
      onWebglFailed?.();
      return;
    }

    const program = gl.createProgram();
    if (!program) {
      onWebglFailed?.();
      return;
    }
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      gl.deleteProgram(program);
      onWebglFailed?.();
      return;
    }

    gl.useProgram(program);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]),
      gl.STATIC_DRAW,
    );

    const aPos = gl.getAttribLocation(program, 'aPos');
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

    const uRes = gl.getUniformLocation(program, 'uResolution');
    const uTime = gl.getUniformLocation(program, 'uTime');
    const uFrost = gl.getUniformLocation(program, 'uFrost');
    const uLight = gl.getUniformLocation(program, 'uLight');
    const uPointer = gl.getUniformLocation(program, 'uPointer');

    const isSoftwareRenderer = false;

    const resize = () => {
      const maxDpr = isSoftwareRenderer ? 1.0 : window.innerWidth < 768 ? 1.0 : 1.5;
      const dpr = Math.min(window.devicePixelRatio || 1, maxDpr);
      const w = Math.max(1, Math.min(1280, Math.floor(canvas.clientWidth * dpr)));
      const h = Math.max(1, Math.min(900, Math.floor(canvas.clientHeight * dpr)));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      gl.viewport(0, 0, w, h);
    };

    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(canvas);

    let isVisible = true;
    const io = new IntersectionObserver(
      (entries) => {
        isVisible = entries.some((e) => e.isIntersecting);
      },
      { threshold: 0.01 },
    );
    io.observe(canvas);

    const onPointerMove = (e: PointerEvent) => {
      pointerRef.current.x = e.clientX / Math.max(1, window.innerWidth);
      pointerRef.current.y = 1 - e.clientY / Math.max(1, window.innerHeight);
    };
    window.addEventListener('pointermove', onPointerMove, { passive: true });

    let rafId = 0;
    let smoothedFrost = frostRef.current;
    let smoothedLight = themeRef.current === 'light' ? 1 : 0;
    let lastDraw = 0;
    const tStart = performance.now();

    const drawSingle = (now: number) => {
      lastDraw = now;
      const targetFrost = frostRef.current;
      const targetLight = themeRef.current === 'light' ? 1 : 0;
      if (isSoftwareRenderer || reducedMotion) {
        smoothedFrost = targetFrost;
        smoothedLight = targetLight;
      } else {
        smoothedFrost += (targetFrost - smoothedFrost) * 0.12;
        smoothedLight += (targetLight - smoothedLight) * 0.16;
      }

      gl.uniform2f(uRes, canvas.width, canvas.height);
      gl.uniform1f(uTime, reducedMotion || isSoftwareRenderer ? 0 : (now - tStart) * 0.001);
      gl.uniform1f(uFrost, smoothedFrost);
      gl.uniform1f(uLight, smoothedLight);
      gl.uniform2f(uPointer, pointerRef.current.x, pointerRef.current.y);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    };

    const drawFrame = (now: number) => {
      if (!document.hidden && isVisible) {
        const transitioning =
          Math.abs(smoothedFrost - frostRef.current) > 0.003 ||
          Math.abs(smoothedLight - (themeRef.current === 'light' ? 1 : 0)) > 0.005;
        const minInterval = transitioning ? 16 : window.innerWidth < 768 ? 66 : 33;
        if (now - lastDraw >= minInterval || lastDraw === 0) {
          drawSingle(now);
        }
      }
      if (!reducedMotion && !isSoftwareRenderer) {
        rafId = window.requestAnimationFrame(drawFrame);
      }
    };

    // On software rasterizers, redraw cleanly only when props change instead of burning CPU at 60Hz.
    const onPropCheck = isSoftwareRenderer
      ? window.setInterval(() => {
          if (
            !document.hidden &&
            isVisible &&
            (Math.abs(smoothedFrost - frostRef.current) > 0.004 ||
              Math.abs(smoothedLight - (themeRef.current === 'light' ? 1 : 0)) > 0.01)
          ) {
            drawSingle(performance.now());
          }
        }, 120)
      : 0;

    drawFrame(performance.now());

    return () => {
      window.cancelAnimationFrame(rafId);
      if (onPropCheck) window.clearInterval(onPropCheck);
      window.removeEventListener('pointermove', onPointerMove);
      ro.disconnect();
      io.disconnect();
      gl.deleteBuffer(buf);
      gl.deleteProgram(program);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
    };
  }, [reducedMotion, onWebglFailed]);

  return (
    <canvas
      ref={canvasRef}
      className="hero-canvas-el"
      aria-hidden="true"
    />
  );
}
