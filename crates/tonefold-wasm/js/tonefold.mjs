// Tonefold speech in the browser or Node, over the WebAssembly build. No dependencies.
//
//   import { Tonefold } from './tonefold.mjs';
//   const tf = await Tonefold.load(await (await fetch('tonefold_wasm.wasm')).arrayBuffer());
//   const call = tf.call({ callerRate: 16000, agentRate: 16000 });
//   const lines = call.push(0, callerFloat32);   // string[]: lines that became final
//   call.push(1, agentFloat32);                  // keep the channels in step (same duration)
//   call.peek(0);                                // provisional line for the caller's latest turn
//   call.finish(); call.transcript();
//
// Audio never leaves the page: only the returned lines do.
export class Tonefold {
  static async load(bytes) {
    const { instance } = await WebAssembly.instantiate(bytes, {});
    return new Tonefold(instance.exports);
  }
  constructor(x) {
    this.x = x;
    this.dec = new TextDecoder();
    this.enc = new TextEncoder();
  }
  /**
   * Describe a piece of music: `planes` is one Float32Array per channel (all the same length) at `rate` Hz, decoded by the
   * page. Returns { card(tier = 'standard', audience = 'text'), json() }. One track at a time; call `free()` when done.
   * Runs on one thread, so use it from a Web Worker to keep the page responsive.
   */
  music(planes, rate, name = 'track') {
    const x = this.x;
    const frames = planes[0].length;
    const bytes = planes.length * frames * 4;
    const p = x.tf_alloc(bytes);
    planes.forEach((pl, i) => new Float32Array(x.memory.buffer, p + i * frames * 4, frames).set(pl));
    const nb = this.enc.encode(name);
    const np = x.tf_alloc(nb.length);
    new Uint8Array(x.memory.buffer, np, nb.length).set(nb);
    const status = x.tf_music_analyze(rate, planes.length, frames, p, np, nb.length);
    x.tf_free(p, bytes);
    x.tf_free(np, nb.length);
    const read = (n) => (n === 0 ? '' : this.dec.decode(new Uint8Array(x.memory.buffer, x.tf_music_out_ptr(), n)));
    if (status !== 0) throw new Error(read(x.tf_music_card(1, 0)) || 'the track could not be analysed');
    const tiers = { brief: 0, standard: 1, full: 2 };
    const aud = { text: 0, audio: 1, small: 2 };
    return {
      card: (tier = 'standard', audience = 'text') => read(x.tf_music_card(tiers[tier] ?? 1, aud[audience] ?? 0)),
      json: () => JSON.parse(read(x.tf_music_json())),
      free: () => x.tf_music_free(),
    };
  }
  version() {
    const c = this.call();
    const s = this.#read(c.h, this.x.tf_version(c.h));
    c.free();
    return s;
  }
  guardrail() {
    const c = this.call();
    const n = this.x.tf_guardrail(c.h);
    const s = this.#read(c.h, n);
    c.free();
    return s;
  }
  call({ callerRate = 16000, agentRate = callerRate, humanAgent = false } = {}) {
    return new Call(this, this.x.tf_new(callerRate, agentRate, humanAgent ? 1 : 0));
  }
  #read(h, n) {
    return n === 0 ? '' : this.dec.decode(new Uint8Array(this.x.memory.buffer, this.x.tf_out_ptr(h), n));
  }
  _read(h, n) {
    return this.#read(h, n);
  }
}
class Call {
  constructor(tf, h) {
    this.tf = tf;
    this.h = h;
  }
  #lines(n) {
    const s = this.tf._read(this.h, n);
    return s ? s.split('\n') : [];
  }
  push(channel, samples) {
    const x = this.tf.x;
    const bytes = samples.length * 4;
    const p = x.tf_alloc(bytes);
    new Float32Array(x.memory.buffer, p, samples.length).set(samples);
    const n = x.tf_push_f32(this.h, channel, p, samples.length);
    x.tf_free(p, bytes);
    return this.#lines(n);
  }
  peek(channel = 0) {
    return this.tf._read(this.h, this.tf.x.tf_peek(this.h, channel)) || null;
  }
  finish() {
    return this.#lines(this.tf.x.tf_finish(this.h));
  }
  transcript(all = false) {
    return this.tf._read(this.h, this.tf.x.tf_transcript(this.h, all ? 1 : 0));
  }
  json() {
    return JSON.parse(this.tf._read(this.h, this.tf.x.tf_json(this.h)));
  }
  summary() {
    return JSON.parse(this.tf._read(this.h, this.tf.x.tf_summary(this.h)));
  }
  /** `{ moments, text }`: what `tonefold hear` finds and prints. Call after `finish()`. */
  moments() {
    return JSON.parse(this.tf._read(this.h, this.tf.x.tf_moments(this.h)));
  }
  signals(obj) {
    const b = this.tf.enc.encode(JSON.stringify(obj));
    const p = this.tf.x.tf_alloc(b.length);
    new Uint8Array(this.tf.x.memory.buffer, p, b.length).set(b);
    const ok = this.tf.x.tf_signals(this.h, p, b.length);
    this.tf.x.tf_free(p, b.length);
    return ok === 1;
  }
  free() {
    this.tf.x.tf_free_call(this.h);
  }
}
