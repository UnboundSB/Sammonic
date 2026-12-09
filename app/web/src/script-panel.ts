/**
 * script-panel — writes a SCRIPT, from the user's own words.
 *
 * This is the panel that closes the loop. Every other panel either edits a
 * script that already exists (the editor), renders one to audio (generate),
 * or trains the model that writes them (train). None of them MAKES one.
 *
 * POST /script takes the user's freeform context and the pipeline's intake
 * phase turns it into a brief and an outline:
 *
 *     context -> brief (scene, images, tone, prohibitions) -> outline
 *             -> section briefs -> G -> lint -> D -> memory -> script.txt
 *
 * The outline is what the panel shows back. It matters for two reasons:
 *  - the user can see what the intake decided before the script exists, and
 *    correct it, instead of finding out after a ten-minute generation;
 *  - when the script is wrong, the first question is "what did the brief
 *    actually say?", and the brief is right here.
 *
 * ONE WATCHED JOB. The shell owns the polling and watches exactly one job
 * at a time, so this panel starts its job through `store.startWatching`
 * and reads its snapshot through `store.watchedJob("script")` — it never
 * polls on its own.
 */

import { LitElement, html, css } from "lit";
import { customElement, state } from "lit/decorators.js";

import * as api from "./api";
import { store } from "./state";
import type { JobStatus, ScriptBrief, ScriptOutlineEntry, ScriptResult } from "./api";
import type { AppState } from "./state";

/** The `@@RESULT` payload of a finished script job, or null. */
function scriptResult(job: JobStatus | null): ScriptResult | null {
  if (job === null || job.result === null) return null;
  const result = job.result;
  if (typeof (result as ScriptResult).chars !== "number") return null;
  if (typeof (result as ScriptResult).script !== "string") return null;
  return result as ScriptResult;
}

/** The brief from a finished job, or null. */
function scriptBrief(job: JobStatus | null): ScriptBrief | null {
  const result = scriptResult(job);
  if (result === null) return null;
  return result.brief ?? null;
}

/** The outline from a finished job, or null. */
function scriptOutline(job: JobStatus | null): ScriptOutlineEntry[] | null {
  const result = scriptResult(job);
  if (result === null) return null;
  return result.outline ?? null;
}

@customElement("script-panel")
export class ScriptPanel extends LitElement {
  static override styles = css`
    :host { display: block; }
    section {
      background: var(--panel-bg, #1b1e24);
      border: 1px solid var(--panel-border, #2c313a);
      border-radius: 8px; padding: 12px 14px;
    }
    .head { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 8px; }
    h2 { font-size: 13px; margin: 0; letter-spacing: 0.06em; text-transform: uppercase; color: var(--fg-dim, #9aa3af); }
    .spacer { flex: 1; }
    .state { font-size: 12px; color: var(--fg-dim, #9aa3af); font-family: ui-monospace, monospace; }
    .state.running { color: var(--accent, #7cc7ff); }
    .state.done { color: var(--ok, #6fd08c); }
    .state.error, .state.cancelled { color: var(--error, #ef6a6a); }
    label { font-size: 12px; color: var(--fg-dim, #9aa3af); display: block; margin: 6px 0 2px; }
    input, textarea {
      width: 100%; box-sizing: border-box; background: #101216; color: var(--fg, #e6e8ec);
      border: 1px solid var(--panel-border, #2c313a); border-radius: 6px; padding: 6px 8px;
      font-family: ui-monospace, monospace; font-size: 12px;
    }
    textarea {
      min-height: 110px; resize: vertical; line-height: 1.5;
      font-family: system-ui, "Segoe UI", sans-serif; font-size: 13px;
    }
    .row { display: flex; gap: 8px; margin-top: 10px; }
    .row .narrow { max-width: 120px; }
    button {
      background: #262b33; color: var(--fg, #e6e8ec);
      border: 1px solid var(--panel-border, #2c313a); border-radius: 6px;
      padding: 5px 10px; font-size: 12px; cursor: pointer;
    }
    button:hover:not(:disabled) { border-color: var(--accent, #7cc7ff); }
    button:disabled { opacity: 0.45; cursor: not-allowed; }
    button.primary { border-color: var(--accent, #7cc7ff); color: var(--accent, #7cc7ff); }
    button.danger { color: var(--error, #ef6a6a); }
    .bar { height: 8px; background: #101216; border: 1px solid var(--panel-border, #2c313a); border-radius: 4px; margin: 10px 0 4px; overflow: hidden; }
    .bar > div { height: 100%; background: var(--accent, #7cc7ff); transition: width 0.3s; }
    .meta { font-size: 12px; color: var(--fg-dim, #9aa3af); font-family: ui-monospace, monospace; }
    pre {
      background: #101216; border: 1px solid var(--panel-border, #2c313a); border-radius: 6px;
      padding: 8px; font-size: 11px; line-height: 1.45; max-height: 220px; overflow: auto;
      white-space: pre-wrap; color: var(--fg-dim, #9aa3af); margin: 6px 0 0;
    }
    .warn { font-size: 12px; color: var(--warn, #e3b341); margin-top: 8px; }
    .result { font-size: 13px; color: var(--ok, #6fd08c); margin-top: 6px; }
    .error-line { color: var(--error, #ef6a6a); font-size: 12px; }
    .brief { margin-top: 10px; border-top: 1px solid var(--panel-border, #2c313a); padding-top: 8px; }
    .brief h3 { font-size: 12px; margin: 8px 0 4px; color: var(--fg-dim, #9aa3af); text-transform: uppercase; letter-spacing: 0.05em; }
    .field { font-size: 12px; margin: 2px 0; }
    .field b { color: var(--fg, #e6e8ec); font-weight: 600; }
    .outline { list-style: none; margin: 4px 0 0; padding: 0; }
    .outline li { font-size: 12px; line-height: 1.45; margin: 4px 0; padding-left: 8px; border-left: 2px solid var(--panel-border, #2c313a); }
    .outline .phase { color: var(--accent, #7cc7ff); font-family: ui-monospace, monospace; }
    .help { font-size: 12px; color: var(--fg-dim, #9aa3af); margin-top: 8px; max-width: 90ch; }
  `;

  @state() private app: AppState = store.getState();

  private unsubscribe: (() => void) | null = null;

  override connectedCallback(): void {
    super.connectedCallback();
    this.unsubscribe = store.subscribe((next) => {
      this.app = next;
    });
  }

  override disconnectedCallback(): void {
    super.disconnectedCallback();
    this.unsubscribe?.();
    this.unsubscribe = null;
  }

  private get job(): JobStatus | null {
    return store.watchedJob("script");
  }

  /**
   * Non-null while another GPU job holds the card. Writing a script starts
   * llama-server, so it takes the same lease the trainer and the renderer
   * take — and they cannot run at the same time.
   */
  private gpuConflict(): string | null {
    const { gpuBusyWith, job } = this.app;
    if (gpuBusyWith === null) return null;
    if (job !== null && job.id === gpuBusyWith) return null;
    return `GPU is busy with ${gpuBusyWith} — writing a script, training and rendering all share the card.`;
  }

  private async start(): Promise<void> {
    store.setBusy("script", true);
    try {
      const started = await api.scriptStart(
        this.app.scriptTheme,
        this.app.scriptMinutes,
        this.app.scriptContext,
        this.app.scriptOut,
      );
      store.startWatching("script", started.job);
    } catch (err) {
      store.setBusy("script", false);
      store.setNotice({ level: "error", text: `script: ${api.errorMessage(err)}` });
    }
  }

  private async cancelJob(): Promise<void> {
    const job = this.job;
    if (job === null) return;
    try {
      await api.cancel(job.id); // the poller picks up the `cancelled` state
    } catch (err) {
      store.setNotice({ level: "error", text: `cancel: ${api.errorMessage(err)}` });
    }
  }

  /** Opens the finished script in the editor, replacing its document. */
  private async openInEditor(): Promise<void> {
    const result = scriptResult(this.job);
    if (result === null) return;
    try {
      const read = await api.scriptRead(result.script);
      store.requestEditorSeed(read.text);
      store.setScriptPath(result.script);
      store.setNotice({
        level: "info",
        text: `Opened ${read.bytes} bytes of ${result.script} in the editor.`,
      });
    } catch (err) {
      store.setNotice({ level: "error", text: `open: ${api.errorMessage(err)}` });
    }
  }

  /** Points the render panel at the script that was just written. */
  private async handToGenerate(): Promise<void> {
    const result = scriptResult(this.job);
    if (result === null) return;
    store.setScriptPath(result.script);
    const reference = this.app.referencePath.trim();
    if (reference.length === 0) {
      store.setNotice({ level: "info", text: `Script path set to ${result.script}.` });
      return;
    }
    store.setBusy("generate", true);
    try {
      const started = await api.generate(result.script, reference);
      store.startWatching("generate", started.job);
    } catch (err) {
      store.setBusy("generate", false);
      store.setNotice({ level: "error", text: `generate: ${api.errorMessage(err)}` });
    }
  }

  override render() {
    const { scriptContext, scriptTheme, scriptMinutes, scriptOut } = this.app;
    const job = this.job;
    const busy = this.app.busy.script;
    const live = job !== null && !api.isTerminalJobState(job.state);
    const progress = job?.progress ?? null;
    const fraction = job?.progress_fraction ?? null;
    const pct = fraction === null ? 0 : Math.round(fraction * 100);
    const result = scriptResult(job);
    const brief = scriptBrief(job);
    const outline = scriptOutline(job);
    const conflict = this.gpuConflict();
    const intake = progress?.stage === "intake";

    return html`
      <section>
        <div class="head">
          <h2>Script — write it from your own words</h2>
          <span class="spacer"></span>
          <span class="state ${job?.state ?? ""}">${job === null ? "idle" : `${job.state}${job.id ? ` · ${job.id}` : ""}`}</span>
        </div>

        <label for="context">Your description — the intake phase turns this into the outline</label>
        <textarea
          id="context"
          placeholder="A quiet harbour at dawn. The smell of salt on wet stone, the creak of rope on a mooring post. No counting. Slow and warm."
          .value=${scriptContext}
          @input=${(event: Event) =>
            store.setScriptContext((event.currentTarget as HTMLTextAreaElement).value)}
        ></textarea>

        <div class="row">
          <div style="flex: 1">
            <label for="theme">Theme (used when there is no context to read a scene from)</label>
            <input
              id="theme"
              .value=${scriptTheme}
              @input=${(event: Event) =>
                store.setScriptTheme((event.currentTarget as HTMLInputElement).value)}
            />
          </div>
          <div class="narrow">
            <label for="minutes">Minutes</label>
            <input
              id="minutes"
              type="number"
              min="1"
              max="240"
              .value=${String(scriptMinutes)}
              @input=${(event: Event) => {
                const value = Number((event.currentTarget as HTMLInputElement).value);
                if (Number.isFinite(value) && value > 0) store.setScriptMinutes(value);
              }}
            />
          </div>
          <div class="narrow">
            <label for="out">Output</label>
            <input
              id="out"
              .value=${scriptOut}
              @input=${(event: Event) =>
                store.setScriptOut((event.currentTarget as HTMLInputElement).value)}
            />
          </div>
        </div>

        <div class="row">
          <button type="button" class="primary" ?disabled=${busy || live || conflict !== null} @click=${() => void this.start()}>
            Write the script
          </button>
          <button type="button" class="danger" ?disabled=${!live} @click=${() => void this.cancelJob()}>
            Cancel
          </button>
          <button type="button" ?disabled=${result === null} @click=${() => void this.openInEditor()}>
            Open in editor
          </button>
          <button type="button" ?disabled=${result === null} @click=${() => void this.handToGenerate()}>
            Render it
          </button>
        </div>

        ${conflict !== null ? html`<div class="warn">${conflict}</div>` : ""}

        ${job !== null && job.error !== null ? html`<div class="error-line">${job.error}</div>` : ""}

        <div class="bar" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}">
          <div style="width: ${pct}%"></div>
        </div>
        <div class="meta">
          ${intake
            ? "reading the brief…"
            : progress !== null && typeof progress.i === "number"
              ? `section ${progress.i}/${progress.total ?? "?"} · ${progress.attempts ?? 1} attempt(s)${progress.accepted === false ? " · rejected by the gate" : ""}${typeof progress.score === "number" ? ` · score ${progress.score.toFixed(2)}` : ""}`
              : pct > 0
                ? `${pct}%`
                : "idle"}
        </div>

        ${result !== null
          ? html`<div class="result">
              done — ${result.script} (${result.chars} chars, ${result.minutes.toFixed(1)} min of speech,
              ${result.sections} sections, ${result.elapsed_s.toFixed(0)}s)
            </div>`
          : ""}

        ${brief !== null
          ? html`<div class="brief">
              <h3>Brief <span style="text-transform: none">(${brief.source})</span></h3>
              <div class="field"><b>scene</b> — ${brief.scene}</div>
              <div class="field"><b>opens on</b> — ${brief.opening_image}</div>
              <div class="field"><b>leaves on</b> — ${brief.closing_image}</div>
              ${brief.tone ? html`<div class="field"><b>tone</b> — ${brief.tone}</div>` : ""}
              ${brief.avoid.length > 0
                ? html`<div class="field"><b>never mentions</b> — ${brief.avoid.join(", ")}</div>`
                : ""}
              ${brief.notes.length > 0
                ? html`<ul class="outline">${brief.notes.map((n) => html`<li>${n}</li>`)}</ul>`
                : ""}
            </div>`
          : ""}

        ${outline !== null && outline.length > 0
          ? html`<div class="brief">
              <h3>Outline</h3>
              <ul class="outline">
                ${outline.map(
                  (entry) => html`<li>
                    <span class="phase">${entry.phase}</span> — ${entry.brief}
                  </li>`,
                )}
              </ul>
            </div>`
          : ""}

        ${job !== null && job.log_tail.length > 0
          ? html`<pre tabindex="0">${job.log_tail.join("\n")}</pre>`
          : ""}

        <div class="help">
          The context is read twice: once by rule (the duration, the prohibitions, the tone) and
          once by G (the scene, the opening image, the closing image). If the model layer fails
          the run continues with the rule layer alone — the brief is an improvement, never a
          dependency. The outline replaces the words in the section briefs and nothing else: the
          number of sections and their lengths still come from the duration alone.
        </div>
      </section>
    `;
  }
}
