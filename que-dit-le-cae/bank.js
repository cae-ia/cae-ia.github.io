// Question bank: decides whether a user's question is the SAME as a prepared one. Strict on purpose: a wrong answer is worse than none.
import { tokens, stem, fold, SYNONYMS } from "./search.js?v=mxjmb2g3";
const DIR = { up: "augmenter augmentation hausse hausser relever releve accroitre monter plus davantage renforcer revaloriser", down: "baisser baisse reduire reduction diminuer diminution moins alleger couper limiter", stop: "supprimer suppression abolir abandonner arreter enlever renoncer interdire interdiction fin finir retirer", keep: "garder maintenir conserver continuer prolonger" };
const D = {}; for (const [k, v] of Object.entries(DIR)) v.split(" ").forEach(w => D[stem(w)] = k);
const raw = s => (fold(s).match(/[a-z0-9]+/g) || []).map(stem);
const dirs = s => new Set(raw(s).map(w => D[w]).filter(Boolean));
// words that change the question when they appear only on one side
const FILL = new Set("vraiment encore toujours jamais bien mieux bon mauvais vrai savoir possible aujourd hui actuellement france francais francaise pays gens personne question probleme chose aller venir pouvoir vouloir devoir penser croire concretement exactement finalement juste etat aussi tant trop beaucoup".split(" ").map(stem));
export class Bank {
  constructor(items, cfg = {}) { // items: [{q, alt:[]}]
    this.items = items; this.cfg = { open: .92, near: .36, ...cfg };
    this.V = []; items.forEach((x, i) => [x.q, ...(x.alt || [])].forEach((t, k) => { if (x.skip !== k) this.V.push({ i, t: new Set(tokens(t).filter(w => !FILL.has(w))), d: dirs(t) }); }));
    this.df = new Map(); items.forEach((x, i) => { const U = new Set(this.V.filter(v => v.i === i).flatMap(v => [...v.t])); U.forEach(w => this.df.set(w, (this.df.get(w) || 0) + 1)); });
    this.U = items.map((_, i) => new Set(this.V.filter(v => v.i === i).flatMap(v => [...v.t]))); this.UD = items.map((_, i) => new Set(this.V.filter(v => v.i === i).flatMap(v => [...v.d])));
  }
  idf(w) { return Math.log(1 + this.items.length / ((this.df.get(w) || 0) + .5)); }
  find(text, skip = -1) {
    const q = new Set(tokens(text).filter(w => !FILL.has(w))), qd = dirs(text); if (!q.size) return [];
    const W = [...q].reduce((a, w) => a + this.idf(w), 0), S = new Map();
    for (const v of this.V) { if (v.i === skip || v.skip) continue; let c = 0, vv = 0; v.t.forEach(w => vv += this.idf(w)); q.forEach(w => { if (v.t.has(w)) c += this.idf(w); });
      const cos = c / Math.sqrt(W * vv || 1); if (cos > (S.get(v.i)?.cos || 0)) S.set(v.i, { cos }); }
    return [...S].map(([i, { cos }]) => { // how much of the user's question is covered by all known wordings of this one
      let cov = 0; q.forEach(w => { if (this.U[i].has(w)) cov += this.idf(w); else if ((SYNONYMS.get(w) || []).some(x => this.U[i].has(x))) cov += .6 * this.idf(w); }); cov /= W;
      const opp = (a, b) => qd.has(a) && !this.UD[i].has(a) && this.UD[i].has(b);
      const clash = opp("up", "down") || opp("down", "up") || (qd.has("stop") && !this.UD[i].has("stop")) || (qd.has("keep") && !this.UD[i].has("keep") && this.UD[i].has("stop"));
      return { i, s: (.55 * cos + .45 * cov) * (clash ? .5 : 1), cos, cov, clash }; }).sort((a, b) => b.s - a.s);
  }
  // Shortlist: prepared questions close to the user's, helped by the Notes the search engine ranks first. Opens one only if near-exact.
  match(text, docRank = []) { const bonus = new Map(docRank.slice(0, 6).map((d, r) => [d, .22 - .03 * r]));
    const R = this.find(text).map(r => ({ ...r, s2: r.s + (bonus.get(this.items[r.i].doc) || 0) })); if (docRank.length) this.items.forEach((x, i) => { if (bonus.has(x.doc) && !R.some(r => r.i === i)) R.push({ i, s: 0, cos: 0, cov: 0, s2: bonus.get(x.doc) * .5 }); });
    R.sort((a, b) => b.s2 - a.s2); const same = fold(text).replace(/[^a-z0-9]+/g, ' ').trim(), k = this.items.findIndex(x => fold(x.q).replace(/[^a-z0-9]+/g, ' ').trim() === same), open = k >= 0 ? k : null; // opened only when the wording is identical
    return { open, near: R.filter(r => r.s2 >= this.cfg.near && r.i !== open).slice(0, open === null ? 3 : 2).map(r => r.i), R }; }
  // Type-ahead: prepared questions that contain every word typed so far, the last one possibly unfinished ("TVA", "retraite des fem").
  suggest(text, k = 6) {
    if (!this.P) this.P = this.items.map(x => { const q = raw(x.q), a = [x.q, ...(x.alt || [])].flatMap(s => fold(s).match(/[a-z0-9]+/g) || []); const b = [...(x.rep || []), ...(x.pts || [])].flatMap(z => fold(z.t).match(/[a-z0-9]+/g) || []); return { q: new Set(q), all: new Set(a.map(stem)), words: [...new Set(a)], body: new Set(b.map(stem)), bw: [...new Set(b)] }; });
    const f = fold(text), open = !/\s$/.test(f), w = f.match(/[a-z0-9]+/g) || []; if (!w.length || f.trim().length < 2) return [];
    const part = open ? w.at(-1) : null, full = tokens(open ? w.slice(0, -1).join(" ") : f).filter(x => !FILL.has(x));
    if (part && part.length < 2 && !full.length) return [];
    const R = [];
    this.items.forEach((x, i) => { const P = this.P[i]; let s = 0, inQ = 0;
      for (const t of full) { const ok = P.all.has(t) || (SYNONYMS.get(t) || []).some(y => P.all.has(y)); if (!ok) return; s += this.idf(t); if (P.q.has(t)) inQ++; }
      if (part) { const sp = stem(part), hit = P.words.some(y => y.startsWith(part)) || P.all.has(sp); if (!hit) { if (part.length > 2 || !full.length) return; } else { s += this.idf(sp) || 1; if ([...P.q].some(y => y.startsWith(sp.slice(0, 4)) )) inQ++; } }
      R.push({ i, s: s + inQ * .8 + (x.top ? .3 : 0) - x.q.length / 400 }); });
    R.sort((a, b) => b.s - a.s);
    if (R.length < k && (full.length || (part && part.length >= 3))) { // second tier: the answer itself mentions the words (e.g. "TVA" inside an answer on taxes)
      const S2 = []; this.items.forEach((x, i) => { if (R.some(r => r.i === i)) return; const P = this.P[i]; let s = 0;
        for (const t of full) { if (!P.body.has(t) && !P.all.has(t)) return; s += this.idf(t); }
        if (part && !(P.bw.some(y => y.startsWith(part)) || P.words.some(y => y.startsWith(part)))) return; S2.push({ i, s: s + (x.top ? .3 : 0), tier: 2 }); });
      S2.sort((a, b) => b.s - a.s).slice(0, k - R.length).forEach(r => R.push(r)); }
    if (R.length < 3 && full.length >= 2) this.find(text).filter(r => r.s >= .45 && !R.some(z => z.i === r.i)).slice(0, 3 - R.length).forEach(r => R.push(r));
    return R.slice(0, k).map(r => r.i);
  }
}
