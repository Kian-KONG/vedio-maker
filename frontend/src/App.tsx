import { useEffect, useState } from "react";
import {
  API_BASE,
  getModelStatus,
  listTasks,
  runI2V,
  runT2V,
  type ModelStatus,
  type Task,
} from "./api/client";

type Mode = "i2v" | "t2v";

export function App() {
  const [status, setStatus] = useState<ModelStatus | null>(null);
  const [tasks, setTasks] = useState<Task[]>([]);
  const [mode, setMode] = useState<Mode>("t2v");
  const [imagePath, setImagePath] = useState("examples/input.jpg");
  const [prompt, setPrompt] = useState(
    "A white cat wearing sunglasses sits on a surfboard, cinematic slow push-in, ocean breeze, high detail",
  );
  const [preset, setPreset] = useState("draft");
  const [seed, setSeed] = useState(42);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function refresh() {
    try {
      const [modelStatus, taskList] = await Promise.all([getModelStatus(), listTasks()]);
      setStatus(modelStatus);
      setTasks(taskList.tasks);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => {
      void refresh();
    }, 2500);
    return () => window.clearInterval(timer);
  }, []);

  const modeReady = status?.tasks?.[mode]?.ready === true;

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      if (mode === "i2v") {
        await runI2V({ image_path: imagePath, prompt, preset, seed });
      } else {
        await runT2V({ prompt, preset, seed });
      }
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="app">
      <header className="hero">
        <h1 className="brand">Video Maker</h1>
        <p className="tagline">
          Wan2.2 本地图生视频 / 文生视频。PyTorch + GGUF 双专家，ModelScope 国内源，节点工作流可扩展。
        </p>
      </header>

      <div className="grid">
        <section className="panel">
          <h2>生成任务</h2>
          <div className="actions" style={{ marginBottom: 14 }}>
            <button
              type="button"
              className={mode === "t2v" ? undefined : "secondary"}
              onClick={() => setMode("t2v")}
            >
              文生视频 T2V
            </button>
            <button
              type="button"
              className={mode === "i2v" ? undefined : "secondary"}
              onClick={() => setMode("i2v")}
            >
              图生视频 I2V
            </button>
          </div>
          <form onSubmit={onSubmit}>
            {mode === "i2v" ? (
              <div className="field">
                <label htmlFor="image">本地图片路径</label>
                <input
                  id="image"
                  value={imagePath}
                  onChange={(e) => setImagePath(e.target.value)}
                  placeholder="/absolute/path/to/image.jpg"
                />
              </div>
            ) : null}
            <div className="field">
              <label htmlFor="prompt">Prompt</label>
              <textarea
                id="prompt"
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
              />
            </div>
            <div className="row">
              <div className="field">
                <label htmlFor="preset">Preset</label>
                <select
                  id="preset"
                  value={preset}
                  onChange={(e) => setPreset(e.target.value)}
                >
                  <option value="draft">draft</option>
                  <option value="quality">quality</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="seed">Seed</label>
                <input
                  id="seed"
                  type="number"
                  value={seed}
                  onChange={(e) => setSeed(Number(e.target.value))}
                />
              </div>
            </div>
            <div className="actions">
              <button type="submit" disabled={busy || !modeReady}>
                {busy ? "提交中..." : "开始生成"}
              </button>
              <button type="button" className="secondary" onClick={() => void refresh()}>
                刷新状态
              </button>
            </div>
          </form>
          {error ? <p className="muted" style={{ color: "var(--danger)" }}>{error}</p> : null}
        </section>

        <aside className="panel">
          <h2>模型状态</h2>
          {status ? (
            <>
              {(["t2v", "i2v"] as const).map((task) => {
                const info = status.tasks?.[task];
                const ready = info?.ready === true;
                return (
                  <div key={task} style={{ marginBottom: 12 }}>
                    <div className={`status-pill ${ready ? "ready" : "missing"}`}>
                      <span>
                        {task.toUpperCase()} {ready ? "Ready" : "Missing"}
                      </span>
                    </div>
                    {!ready && info?.missing?.length ? (
                      <p className="muted">缺少：{info.missing.join(", ")}</p>
                    ) : null}
                  </div>
                );
              })}
              <p className="muted">目录：<code>{status.models_dir}</code></p>
              <p className="muted">量化：<code>{status.quant}</code></p>
              <p className="muted">
                下载：<code>make download-models ARGS='--task all'</code>
              </p>
              <p className="muted">API：<code>{API_BASE}</code></p>
            </>
          ) : (
            <p className="muted">正在连接后端...</p>
          )}
        </aside>
      </div>

      <section className="panel" style={{ marginTop: 20 }}>
        <h2>任务队列</h2>
        <div className="task-list">
          {tasks.length === 0 ? (
            <p className="muted">暂无任务</p>
          ) : (
            tasks.map((task) => (
              <article className="task" key={task.id}>
                <header>
                  <strong>{task.kind}</strong>
                  <span className="muted">{task.status}</span>
                </header>
                <p className="muted">{task.message || task.error || "—"}</p>
                <div className="bar">
                  <span style={{ width: `${Math.round(task.progress * 100)}%` }} />
                </div>
                {task.result?.output_path ? (
                  <p className="muted">
                    输出：<code>{task.result.output_path}</code>
                  </p>
                ) : null}
              </article>
            ))
          )}
        </div>
      </section>
    </div>
  );
}
