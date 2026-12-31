import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RotateCcw, Sparkles } from "lucide-react";
import type { OptimizeRequest, OptimizeSurfaceResponse, SurfacePoint } from "../types";

interface TradeOff3DSurfaceProps {
  data: OptimizeSurfaceResponse;
  config: OptimizeRequest;
  onApplyPoint: (maxSpotFraction: number, targetUtilPct: number) => void;
}

export default function TradeOff3DSurface({
  data,
  config,
  onApplyPoint,
}: TradeOff3DSurfaceProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);

  const [hovered, setHovered] = useState<SurfacePoint | null>(null);
  const [webglError, setWebglError] = useState<string | null>(null);

  const { recommended_point: recommended, points, spot_fractions_pct: spotCols, target_utils_pct: utilRows } = data;

  const stats = useMemo(() => {
    const vals = points.map((p) => p.risk_adjusted_savings);
    const minSav = Math.min(...vals, 0);
    const maxSav = Math.max(...vals, 1);
    const paretoCount = points.filter((p) => p.is_pareto).length;
    return { minSav, maxSav, range: Math.max(0.01, maxSav - minSav), paretoCount };
  }, [points]);

  useEffect(() => {
    const host = containerRef.current;
    if (!host) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    } catch {
      setWebglError("WebGL is unavailable in this browser context; use the summary metrics below.");
      return;
    }

    const width = Math.max(320, host.clientWidth);
    const height = Math.max(320, host.clientHeight);
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0x0b1220, 1);
    host.innerHTML = "";
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x0b1220, 0.032);

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);
    camera.position.set(6.4, 5.2, 6.6);
    cameraRef.current = camera;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0, 1.0, 0);
    controls.minDistance = 4.5;
    controls.maxDistance = 15;
    controls.maxPolarAngle = Math.PI * 0.48;
    controlsRef.current = controls;

    // Studio Lighting
    scene.add(new THREE.AmbientLight(0xcbd5e1, 0.85));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.4);
    keyLight.position.set(6, 10, 5);
    scene.add(keyLight);
    const rimLight = new THREE.PointLight(0x06b6d4, 1.6, 20);
    rimLight.position.set(-5, 4, -5);
    scene.add(rimLight);

    // Base grid platform
    const grid = new THREE.GridHelper(6.4, 12, 0x1e293b, 0x162033);
    grid.position.y = -0.02;
    scene.add(grid);

    const nCols = spotCols.length;
    const nRows = utilRows.length;
    const span = 5.2;
    const maxH = 2.7;

    const toCoord = (cIdx: number, rIdx: number, sav: number) => {
      const x = ((cIdx / Math.max(1, nCols - 1)) - 0.5) * span;
      const z = ((rIdx / Math.max(1, nRows - 1)) - 0.5) * span;
      const normY = (sav - stats.minSav) / stats.range;
      const y = 0.18 + normY * maxH;
      return new THREE.Vector3(x, y, z);
    };

    // Build smooth vertex-colored triangle mesh across the 7x7 grid
    if (nCols >= 2 && nRows >= 2 && points.length === nCols * nRows) {
      const positions: number[] = [];
      const colors: number[] = [];
      const indices: number[] = [];

      const cLow = new THREE.Color(0x1d4ed8);
      const cMid = new THREE.Color(0x0d9488);
      const cHigh = new THREE.Color(0xf59e0b);

      for (let r = 0; r < nRows; r++) {
        for (let c = 0; c < nCols; c++) {
          const pt = points[r * nCols + c];
          const v = toCoord(c, r, pt.risk_adjusted_savings);
          positions.push(v.x, v.y, v.z);
          const t = Math.max(0, Math.min(1, (pt.risk_adjusted_savings - stats.minSav) / stats.range));
          const col = t < 0.55 ? cLow.clone().lerp(cMid, t / 0.55) : cMid.clone().lerp(cHigh, (t - 0.55) / 0.45);
          colors.push(col.r, col.g, col.b);
        }
      }

      for (let r = 0; r < nRows - 1; r++) {
        for (let c = 0; c < nCols - 1; c++) {
          const a = r * nCols + c;
          const b = a + 1;
          const d = (r + 1) * nCols + c;
          const e = d + 1;
          indices.push(a, d, b, b, d, e);
        }
      }

      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
      geo.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
      geo.setIndex(indices);
      geo.computeVertexNormals();

      const surfMat = new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.35,
        metalness: 0.25,
        side: THREE.DoubleSide,
        transparent: true,
        opacity: 0.9,
      });
      scene.add(new THREE.Mesh(geo, surfMat));

      const wireMat = new THREE.MeshBasicMaterial({
        color: 0xe2e8f0,
        wireframe: true,
        transparent: true,
        opacity: 0.18,
      });
      scene.add(new THREE.Mesh(geo, wireMat));
    }

    // Interactive pickable spheres + Pareto frontier highlights
    const sphereGeo = new THREE.SphereGeometry(0.085, 16, 16);
    const pickables: THREE.Mesh[] = [];
    const activeSpotPct = Math.round(config.max_spot_fraction * 100);

    points.forEach((pt, idx) => {
      const r = Math.floor(idx / nCols);
      const c = idx % nCols;
      const pos = toCoord(c, r, pt.risk_adjusted_savings);
      const isRecommended =
        pt.spot_cap_pct === recommended.spot_cap_pct &&
        pt.target_utilization_pct === recommended.target_utilization_pct;
      const isCurrent =
        Math.abs(pt.spot_cap_pct - activeSpotPct) <= 8 &&
        Math.abs(pt.target_utilization_pct - config.target_utilization_pct) <= 3;

      let hex = 0x64748b;
      let scale = 0.72;
      if (isRecommended) {
        hex = 0x14b8a6;
        scale = 1.65;
      } else if (isCurrent) {
        hex = 0xf59e0b;
        scale = 1.5;
      } else if (pt.is_pareto) {
        hex = 0x38bdf8;
        scale = 1.15;
      }

      const mat = new THREE.MeshStandardMaterial({
        color: hex,
        emissive: hex,
        emissiveIntensity: pt.is_pareto || isRecommended || isCurrent ? 0.85 : 0.2,
        roughness: 0.25,
      });
      const marker = new THREE.Mesh(sphereGeo, mat);
      marker.position.copy(pos).add(new THREE.Vector3(0, 0.05, 0));
      marker.scale.setScalar(scale);
      marker.userData = { point: pt };
      scene.add(marker);
      pickables.push(marker);
    });

    // Raycaster for hover + click-to-apply guardrails
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downX = 0;
    let downY = 0;

    const getHit = (ev: PointerEvent): SurfacePoint | null => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(pickables, false);
      if (hits.length > 0 && hits[0].object.userData?.point) {
        return hits[0].object.userData.point as SurfacePoint;
      }
      return null;
    };

    const onPointerDown = (ev: PointerEvent) => {
      downX = ev.clientX;
      downY = ev.clientY;
    };

    const onPointerMove = (ev: PointerEvent) => {
      const hit = getHit(ev);
      setHovered(hit);
      renderer.domElement.style.cursor = hit ? "pointer" : "grab";
    };

    const onPointerUp = (ev: PointerEvent) => {
      const dist = Math.hypot(ev.clientX - downX, ev.clientY - downY);
      if (dist > 6) return; // orbit drag, not click
      const hit = getHit(ev);
      if (hit) {
        onApplyPoint(hit.max_spot_fraction, hit.target_utilization_pct);
      }
    };

    renderer.domElement.addEventListener("pointerdown", onPointerDown);
    renderer.domElement.addEventListener("pointermove", onPointerMove);
    renderer.domElement.addEventListener("pointerup", onPointerUp);

    const resizeObs = new ResizeObserver(() => {
      if (!host) return;
      const nw = Math.max(320, host.clientWidth);
      const nh = Math.max(320, host.clientHeight);
      camera.aspect = nw / nh;
      camera.updateProjectionMatrix();
      renderer.setSize(nw, nh);
    });
    resizeObs.observe(host);

    let raf = 0;
    const renderLoop = () => {
      controls.update();
      renderer.render(scene, camera);
      raf = window.requestAnimationFrame(renderLoop);
    };
    renderLoop();

    return () => {
      window.cancelAnimationFrame(raf);
      resizeObs.disconnect();
      renderer.domElement.removeEventListener("pointerdown", onPointerDown);
      renderer.domElement.removeEventListener("pointermove", onPointerMove);
      renderer.domElement.removeEventListener("pointerup", onPointerUp);
      controls.dispose();
      scene.traverse((obj) => {
        if (obj instanceof THREE.Mesh) {
          obj.geometry.dispose();
          if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
          else obj.material.dispose();
        }
      });
      renderer.dispose();
    };
  }, [points, spotCols, utilRows, stats, config.max_spot_fraction, config.target_utilization_pct, recommended, onApplyPoint]);

  const handleResetCam = () => {
    if (cameraRef.current && controlsRef.current) {
      cameraRef.current.position.set(6.4, 5.2, 6.6);
      controlsRef.current.target.set(0, 1.0, 0);
      controlsRef.current.update();
    }
  };

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex flex-wrap items-center gap-3 text-slate-600 dark:text-slate-300">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-teal-400" />
            Recommended Sweet Spot ({recommended.spot_cap_pct}% Spot · {recommended.target_utilization_pct}% CPU)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-amber-400" />
            Active Settings
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-sky-400" />
            Pareto Frontier ({stats.paretoCount} pts)
          </span>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => onApplyPoint(recommended.max_spot_fraction, recommended.target_utilization_pct)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-teal-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-teal-700"
          >
            <Sparkles className="h-3.5 w-3.5" />
            Apply Optimal ({recommended.spot_cap_pct}% Spot / {recommended.target_utilization_pct}% CPU)
          </button>
          <button
            type="button"
            onClick={handleResetCam}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset View
          </button>
        </div>
      </div>

      {webglError ? (
        <div className="rounded-xl border border-amber-300 bg-amber-50 p-4 text-xs text-amber-900 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-200">
          {webglError}
        </div>
      ) : (
        <div className="relative overflow-hidden rounded-xl border border-slate-800 bg-[#0b1220]">
          <div ref={containerRef} className="h-80 w-full select-none" aria-label="3D FinOps Guardrail Surface" />

          {/* Axis & Interaction Hint */}
          <div className="pointer-events-none absolute left-3 top-3 rounded-lg bg-slate-950/80 px-3 py-2 text-[11px] text-slate-200 backdrop-blur">
            <p className="font-semibold text-sky-300">Drag to orbit · Scroll to zoom · Click any node to apply guardrails</p>
            <p className="text-slate-400">
              X: Spot Cap (0%→100%) · Z: CPU Ceiling (50%→85%) · Height: Risk-Adjusted Savings ($)
            </p>
          </div>

          {/* Hover Telemetry Readout */}
          {hovered ? (
            <div className="pointer-events-none absolute bottom-3 left-3 rounded-lg border border-slate-700 bg-slate-950/90 px-3.5 py-2.5 text-xs text-slate-100 shadow-lg backdrop-blur">
              <div className="flex items-center gap-2 font-bold">
                <span>Spot Cap {hovered.spot_cap_pct}% · CPU Ceiling {hovered.target_utilization_pct}%</span>
                {hovered.is_pareto ? (
                  <span className="rounded bg-sky-500/20 px-1.5 py-0.5 text-[10px] text-sky-300">
                    PARETO
                  </span>
                ) : null}
              </div>
              <p className="mt-1 tabular-nums text-slate-300">
                Savings <strong className="text-teal-400">${hovered.risk_adjusted_savings.toFixed(2)}</strong> ({hovered.savings_pct.toFixed(1)}%) · Optimized ${hovered.optimized_cost.toFixed(2)} · p95 Risk ${hovered.p95_spike_total_cost.toFixed(2)} · {hovered.avg_instances.toFixed(1)} inst
              </p>
            </div>
          ) : null}
        </div>
      )}
    </div>
  );
}
