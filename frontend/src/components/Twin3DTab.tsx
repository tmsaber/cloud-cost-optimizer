import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { Activity, Pause, Play, RotateCcw, ShieldAlert, Zap } from "lucide-react";
import type { OptimizeRequest, OptimizeResponse } from "../types";

interface Twin3DTabProps {
  data: OptimizeResponse;
  config: OptimizeRequest;
  onPatchConfig: (patch: Partial<OptimizeRequest>) => void;
}

interface AssetTemplates {
  Node_SavingsPlan?: THREE.Object3D;
  Node_OnDemand?: THREE.Object3D;
  Node_Spot?: THREE.Object3D;
  Node_RiskShield?: THREE.Object3D;
  AZPad?: THREE.Object3D;
  GatewayHub?: THREE.Object3D;
}

const REPLAY_PRESETS: Array<{ label: string; badge: string; patch: Partial<OptimizeRequest> }> = [
  {
    label: "30d Simulated Stream",
    badge: "Mock",
    patch: { workload: "mock", spot_az_count: 2 },
  },
  {
    label: "NAB EC2 Diurnal (ec2_5f5533)",
    badge: "Real AWS",
    patch: { workload: "nab:ec2_5f5533", spot_az_count: 2 },
  },
  {
    label: "NAB ASG Incident (asg_misconfig)",
    badge: "Anomaly",
    patch: { workload: "nab:asg_misconfig", spot_az_count: 2 },
  },
  {
    label: "NAB Grok ASG (grok_asg)",
    badge: "Bursty",
    patch: { workload: "nab:grok_asg", spot_az_count: 2 },
  },
];

function createFallbackBlade(hexColor: number, isRisk = false): THREE.Object3D {
  const grp = new THREE.Group();
  const body = new THREE.Mesh(
    new THREE.BoxGeometry(0.82, 0.44, 0.82),
    new THREE.MeshStandardMaterial({ color: 0x162033, metalness: 0.78, roughness: 0.28 })
  );
  body.position.y = 0.22;
  grp.add(body);

  const ring = new THREE.Mesh(
    new THREE.BoxGeometry(0.76, 0.06, 0.76),
    new THREE.MeshStandardMaterial({
      color: hexColor,
      emissive: hexColor,
      emissiveIntensity: 0.9,
      roughness: 0.2,
    })
  );
  ring.position.y = 0.46;
  grp.add(ring);

  if (isRisk) {
    const cap = new THREE.Mesh(
      new THREE.BoxGeometry(0.28, 0.14, 0.28),
      new THREE.MeshStandardMaterial({ color: 0xdc2626, emissive: 0xdc2626, emissiveIntensity: 1.2 })
    );
    cap.position.y = 0.56;
    grp.add(cap);
  }
  return grp;
}

function createFallbackPad(): THREE.Object3D {
  const grp = new THREE.Group();
  const pad = new THREE.Mesh(
    new THREE.BoxGeometry(3.2, 0.14, 3.2),
    new THREE.MeshStandardMaterial({ color: 0x0f172a, metalness: 0.65, roughness: 0.32 })
  );
  pad.position.y = 0.07;
  grp.add(pad);
  const edge = new THREE.Mesh(
    new THREE.BoxGeometry(3.24, 0.04, 3.24),
    new THREE.MeshStandardMaterial({ color: 0x06b6d4, emissive: 0x06b6d4, emissiveIntensity: 0.45 })
  );
  edge.position.y = 0.03;
  grp.add(edge);
  return grp;
}

function createFallbackGateway(): THREE.Object3D {
  const grp = new THREE.Group();
  const core = new THREE.Mesh(
    new THREE.BoxGeometry(1.72, 0.46, 0.94),
    new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.8, roughness: 0.25 })
  );
  core.position.y = 0.24;
  grp.add(core);
  const bar = new THREE.Mesh(
    new THREE.BoxGeometry(1.5, 0.1, 0.98),
    new THREE.MeshStandardMaterial({ color: 0x06b6d4, emissive: 0x06b6d4, emissiveIntensity: 0.95 })
  );
  bar.position.y = 0.42;
  grp.add(bar);
  return grp;
}

export default function Twin3DTab({ data, config, onPatchConfig }: Twin3DTabProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const dynamicGroupRef = useRef<THREE.Group | null>(null);
  const templatesRef = useRef<AssetTemplates>({});
  const controlsRef = useRef<OrbitControls | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);

  const [hourIdx, setHourIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [assetsReady, setAssetsReady] = useState<"loading" | "blender_glb" | "fallback">("loading");
  const [webglError, setWebglError] = useState<string | null>(null);

  const { schedule, summary, spot_az_allocations = [] } = data;
  const activeHour = schedule[Math.min(hourIdx, Math.max(0, schedule.length - 1))];

  useEffect(() => {
    setHourIdx(0);
  }, [config.workload, config.region, config.instance_type]);

  useEffect(() => {
    if (!playing || schedule.length === 0) return;
    const id = window.setInterval(() => {
      setHourIdx((prev) => (prev + 1) % schedule.length);
    }, 950);
    return () => window.clearInterval(id);
  }, [playing, schedule.length]);

  const azNames = useMemo(() => {
    if (spot_az_allocations.length >= 2) {
      return spot_az_allocations.slice(0, 2).map((a) => ({
        name: a.availability_zone,
        weight: a.weight,
        sharePct: a.share_pct,
      }));
    }
    const primary = summary.selected_availability_zone || `${config.region}a`;
    const standby = primary.endsWith("a") ? `${config.region}b` : `${config.region}a`;
    return [
      { name: primary, weight: 1.0, sharePct: 100.0 },
      { name: `${standby} (standby)`, weight: 0.0, sharePct: 0.0 },
    ];
  }, [spot_az_allocations, summary.selected_availability_zone, config.region]);

  // Initialize Three.js WebGL Stage & Load Blender .glb Asset Pack
  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    } catch {
      setWebglError("WebGL context is unavailable in this browser; telemetry controls remain active below.");
      return;
    }

    const width = Math.max(360, host.clientWidth);
    const height = Math.max(400, host.clientHeight);
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0x090f1c, 1);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.92;
    host.innerHTML = "";
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x090f1c, 0.024);

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);
    camera.position.set(0.0, 5.8, 8.2);
    cameraRef.current = camera;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.target.set(0, 0.35, -0.4);
    controls.minDistance = 4.5;
    controls.maxDistance = 18;
    controls.maxPolarAngle = Math.PI * 0.47;
    controlsRef.current = controls;

    // 3-Point Studio Lighting calibrated to Blender PBR metals + emissives
    scene.add(new THREE.AmbientLight(0xdbeafe, 0.9));
    const key = new THREE.DirectionalLight(0xffffff, 2.0);
    key.position.set(6, 10, 6);
    scene.add(key);
    const fill = new THREE.DirectionalLight(0x93c5fd, 0.9);
    fill.position.set(-7, 5, 4);
    scene.add(fill);
    const rim = new THREE.PointLight(0x06b6d4, 2.2, 24);
    rim.position.set(0, 4.5, -5.5);
    scene.add(rim);

    // Subtle VPC grid floor
    const grid = new THREE.GridHelper(16, 28, 0x1e293b, 0x111a2d);
    grid.position.y = -0.02;
    scene.add(grid);

    const dynamicGroup = new THREE.Group();
    scene.add(dynamicGroup);
    dynamicGroupRef.current = dynamicGroup;

    let disposed = false;
    const loader = new GLTFLoader();
    loader.load(
      "/models/cluster_modules.glb",
      (gltf) => {
        if (disposed) return;
        const map: AssetTemplates = {};
        const names: Array<keyof AssetTemplates> = [
          "Node_SavingsPlan",
          "Node_OnDemand",
          "Node_Spot",
          "Node_RiskShield",
          "AZPad",
          "GatewayHub",
        ];
        names.forEach((n) => {
          const obj = gltf.scene.getObjectByName(n);
          if (obj) {
            obj.position.set(0, 0, 0);
            obj.traverse((child) => {
              if (child instanceof THREE.Mesh) {
                const mats = Array.isArray(child.material) ? child.material : [child.material];
                mats.forEach((m) => {
                  if (m instanceof THREE.MeshStandardMaterial && m.emissiveIntensity > 1) {
                    m.emissiveIntensity = 1.05;
                  }
                });
              }
            });
            map[n] = obj;
          }
        });
        templatesRef.current = map;
        setAssetsReady("blender_glb");
      },
      undefined,
      () => {
        if (!disposed) setAssetsReady("fallback");
      }
    );

    const resizeObs = new ResizeObserver(() => {
      if (!host) return;
      const nw = Math.max(360, host.clientWidth);
      const nh = Math.max(400, host.clientHeight);
      camera.aspect = nw / nh;
      camera.updateProjectionMatrix();
      renderer.setSize(nw, nh);
    });
    resizeObs.observe(host);

    let raf = 0;
    const startTime = performance.now();
    const animate = () => {
      const t = (performance.now() - startTime) * 0.001;
      if (dynamicGroupRef.current) {
        dynamicGroupRef.current.children.forEach((child) => {
          if (child.userData?.pulse) {
            child.scale.y = 1.0 + 0.06 * Math.sin(t * 4.5 + (child.userData.phase ?? 0));
          }
        });
      }
      controls.update();
      renderer.render(scene, camera);
      raf = window.requestAnimationFrame(animate);
    };
    animate();

    return () => {
      disposed = true;
      window.cancelAnimationFrame(raf);
      resizeObs.disconnect();
      controls.dispose();
      renderer.dispose();
    };
  }, []);

  // Reconcile 3D Cluster Scene whenever active hour, AZ split, or Blender .glb finishes loading
  useEffect(() => {
    const group = dynamicGroupRef.current;
    if (!group || !activeHour) return;

    while (group.children.length > 0) {
      group.remove(group.children[0]);
    }

    const tpl = templatesRef.current;
    const clonePad = () => (tpl.AZPad ? tpl.AZPad.clone(true) : createFallbackPad());
    const cloneGateway = () => (tpl.GatewayHub ? tpl.GatewayHub.clone(true) : createFallbackGateway());
    const cloneBlade = (kind: "sp" | "od" | "spot" | "risk") => {
      if (kind === "sp") return tpl.Node_SavingsPlan ? tpl.Node_SavingsPlan.clone(true) : createFallbackBlade(0x0d9488);
      if (kind === "od") return tpl.Node_OnDemand ? tpl.Node_OnDemand.clone(true) : createFallbackBlade(0x2563eb);
      if (kind === "risk") return tpl.Node_RiskShield ? tpl.Node_RiskShield.clone(true) : createFallbackBlade(0xdc2626, true);
      return tpl.Node_Spot ? tpl.Node_Spot.clone(true) : createFallbackBlade(0xd97706);
    };

    // Region Gateway Hub at front
    const gw = cloneGateway();
    gw.position.set(0, 0, -3.5);
    group.add(gw);

    const isCutoff = activeHour.allocation_mode === "economic_cutoff_on_demand";
    const spineColor = isCutoff ? 0xdc2626 : 0x06b6d4;
    const azCenters = [-2.25, 2.25];

    const spTotal = activeHour.reserved_covered_count ?? 0;
    const odTotal = activeHour.on_demand_flex_count ?? activeHour.on_demand_count;
    const spotTotal = activeHour.spot_count;

    // Distribute tier counts cleanly across active AZs
    const azAllocations = azNames.map((az, idx) => {
      const share = azNames.length === 2 && azNames[1].weight > 0 ? az.weight : idx === 0 ? 1.0 : 0.0;
      return { ...az, share, sp: 0, od: 0, spot: 0 };
    });

    if (azAllocations[1].share > 0) {
      azAllocations[0].sp = Math.ceil(spTotal / 2);
      azAllocations[1].sp = spTotal - azAllocations[0].sp;
      azAllocations[0].od = Math.ceil(odTotal / 2);
      azAllocations[1].od = odTotal - azAllocations[0].od;
      azAllocations[0].spot = Math.round(spotTotal * azAllocations[0].share);
      azAllocations[1].spot = spotTotal - azAllocations[0].spot;
    } else {
      azAllocations[0].sp = spTotal;
      azAllocations[0].od = odTotal;
      azAllocations[0].spot = spotTotal;
    }

    azAllocations.forEach((az, azIdx) => {
      const cx = azCenters[azIdx];
      const pad = clonePad();
      pad.position.set(cx, 0, 0.4);
      if (az.share === 0) {
        pad.scale.set(0.95, 0.75, 0.95);
      }
      group.add(pad);

      // Fiber-optic link connecting GatewayHub -> AZPad
      const start = new THREE.Vector3(0, 0.24, -3.0);
      const end = new THREE.Vector3(cx, 0.14, -1.1);
      const len = start.distanceTo(end);
      const fiber = new THREE.Mesh(
        new THREE.CylinderGeometry(0.03, 0.03, len, 10),
        new THREE.MeshBasicMaterial({ color: az.share > 0 ? spineColor : 0x334155 })
      );
      fiber.position.copy(start).lerp(end, 0.5);
      fiber.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), end.clone().sub(start).normalize());
      group.add(fiber);

      // Build ordered blades on this AZ Pad (up to 9 visible slots cleanly on a 3x3 bay, stacking above 9)
      const queue: Array<"sp" | "od" | "spot" | "risk"> = [];
      for (let i = 0; i < az.sp; i++) queue.push("sp");
      for (let i = 0; i < az.od; i++) queue.push("od");
      for (let i = 0; i < az.spot; i++) queue.push(isCutoff ? "risk" : "spot");
      if (isCutoff && az.spot === 0 && az.share > 0) {
        queue.push("risk");
      }

      const slotOffsets = [-0.95, 0.0, 0.95];
      queue.forEach((kind, slotIdx) => {
        const layer = Math.floor(slotIdx / 9);
        const gridIdx = slotIdx % 9;
        const col = gridIdx % 3;
        const row = Math.floor(gridIdx / 3);
        const blade = cloneBlade(kind);
        blade.position.set(
          cx + slotOffsets[col],
          0.155 + layer * 0.54,
          0.4 + slotOffsets[row]
        );
        blade.userData = { pulse: kind === "spot" || kind === "risk", phase: slotIdx * 0.6 };
        group.add(blade);
      });
    });
  }, [activeHour, azNames, assetsReady]);

  const handleResetCam = () => {
    if (cameraRef.current && controlsRef.current) {
      cameraRef.current.position.set(0.0, 5.8, 8.2);
      controlsRef.current.target.set(0, 0.35, -0.4);
      controlsRef.current.update();
    }
  };

  if (!activeHour) return null;

  const isCutoff = activeHour.allocation_mode === "economic_cutoff_on_demand";
  const spCount = activeHour.reserved_covered_count ?? 0;
  const odFlex = activeHour.on_demand_flex_count ?? activeHour.on_demand_count;
  const tsLabel = new Date(activeHour.timestamp).toUTCString().replace(" GMT", " UTC");

  return (
    <div className="space-y-4">
      {/* Integrated NAB Workload & Incident Replay Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-5 py-3.5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-base font-bold text-slate-900 dark:text-white">
              3D AWS Infrastructure Twin &amp; Live Workload Replay
            </h2>
            <span className="rounded-md bg-slate-100 px-2 py-0.5 text-[11px] font-semibold text-slate-700 dark:bg-slate-800 dark:text-slate-300">
              {assetsReady === "blender_glb" ? "Blender PBR Assets" : assetsReady === "fallback" ? "WebGL Fallback" : "Loading GLB..."}
            </span>
          </div>
          <p className="text-xs text-slate-600 dark:text-slate-400">
            Real-time AZ fleet topology synced to {summary.replay_mode ? "NAB Real AWS Trace" : "Deterministic Simulation"} ({config.instance_type} · {config.region}).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {REPLAY_PRESETS.map((p) => {
            const active = config.workload === p.patch.workload;
            return (
              <button
                key={p.label}
                type="button"
                onClick={() => onPatchConfig(p.patch)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition ${
                  active
                    ? "border-blue-600 bg-blue-600 text-white"
                    : "border-slate-300 bg-white text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                }`}
              >
                <span>{p.label}</span>
                <span className={`rounded px-1 text-[10px] ${active ? "bg-white/20 text-white" : "bg-slate-100 text-slate-600 dark:bg-slate-700 dark:text-slate-300"}`}>
                  {p.badge}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Interactive 3D Stage */}
      {webglError ? (
        <div className="rounded-xl border border-amber-300 bg-amber-50 p-5 text-sm text-amber-900 dark:border-amber-800 dark:bg-amber-950/50 dark:text-amber-200">
          {webglError}
        </div>
      ) : (
        <div className="relative overflow-hidden rounded-xl border border-slate-800 bg-[#090f1c] shadow-lg">
          <div ref={hostRef} className="h-[460px] w-full select-none" aria-label="Blender 3D Cloud Infrastructure Twin" />

          {/* Top-Left Legend HUD */}
          <div className="pointer-events-none absolute left-4 top-4 space-y-1.5 rounded-xl border border-slate-700/70 bg-slate-950/80 px-3.5 py-2.5 text-xs text-slate-200 backdrop-blur">
            <div className="flex items-center gap-3">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-teal-500" />
                Savings Plan ({spCount})
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-blue-600" />
                On-Demand ({odFlex})
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-amber-500" />
                Spot ({activeHour.spot_count})
              </span>
              {isCutoff ? (
                <span className="inline-flex items-center gap-1.5 font-semibold text-red-400">
                  <ShieldAlert className="h-3.5 w-3.5" />
                  Economic Cutoff Active
                </span>
              ) : null}
            </div>
            <p className="text-[11px] text-slate-400">
              Left island: {azNames[0].name} ({azNames[0].sharePct.toFixed(0)}%) · Right island: {azNames[1]?.name ?? "N/A"} ({azNames[1]?.sharePct.toFixed(0) ?? "0"}%)
            </p>
          </div>

          {/* Top-Right Camera Control */}
          <button
            type="button"
            onClick={handleResetCam}
            className="absolute right-4 top-4 inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950/80 px-2.5 py-1.5 text-xs font-semibold text-slate-200 backdrop-blur hover:bg-slate-800"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset View
          </button>

          {/* Bottom Live Hour HUD & Scrubber */}
          <div className="border-t border-slate-800 bg-slate-950/90 px-4 py-3 text-slate-100">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setPlaying((p) => !p)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-blue-700"
                >
                  {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                  {playing ? "Pause Replay" : "Play 24h"}
                </button>
                <span className="font-mono text-xs font-semibold text-sky-300">
                  Hour {hourIdx + 1}/24 · {tsLabel}
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-4 text-xs tabular-nums">
                <span className="inline-flex items-center gap-1 text-slate-300">
                  <Activity className="h-3.5 w-3.5 text-blue-400" />
                  CPU <strong>{activeHour.cpu_forecast.toFixed(1)}%</strong>
                </span>
                <span className="inline-flex items-center gap-1 text-slate-300">
                  <Zap className="h-3.5 w-3.5 text-amber-400" />
                  Spot p50 <strong>${activeHour.spot_price_assumed.toFixed(4)}</strong>
                </span>
                <span className="text-slate-300">
                  Cost <strong>${activeHour.optimized_total_cost.toFixed(3)}/hr</strong>
                </span>
                <span className="font-semibold text-teal-400">
                  Saved ${activeHour.savings.toFixed(3)}/hr
                </span>
              </div>
            </div>

            <div className="mt-2.5 flex items-center gap-3">
              <label htmlFor="twin-hour-scrubber" className="text-[11px] font-semibold text-slate-400">
                Timeline
              </label>
              <input
                id="twin-hour-scrubber"
                type="range"
                min={0}
                max={Math.max(0, schedule.length - 1)}
                step={1}
                value={hourIdx}
                onChange={(e) => {
                  setPlaying(false);
                  setHourIdx(Number(e.target.value));
                }}
                className="w-full accent-teal-500"
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
