// Search engine shared by the web page and the test script (node). No server, no key.
// Steps modelled on "Qu'en dit la Cour ?" (SSP Hub slides, 7 Dec 2026): words + meaning, RRF fusion,
// grouping by publication, small date bonus.
export const STOP = new Set(("a ai ainsi alors au aucun aussi autre autres aux avec avoir ayant c ce cela celle celles celui ces cet cette ceux chaque ci comme comment d dans de des donc dont du elle elles en encore entre est et etaient etait etant ete etre eu eux faire fait faut il ils j je l la le les leur leurs lors lui m ma mais me meme memes mes moi moins mon n ne ni nos notre nous on ont ou par parce pas peu peut peuvent plus plutot pour pourquoi qu quand que quel quelle quelles quels qui quoi s sa sans se selon sera ses si son sont sous sur t ta te tel tels tes toi ton tous tout toute toutes tres tu un une vers vos votre vous y the of and to in is for on with that as by are at from this be an it or cae dit dire conseil analyse economique note notes focus faudrait doit doivent falloir selon").split(" "));
export function stem(w) {
  if (/^\d/.test(w) || w.length < 4) return w;
  if (w.length > 5 && w.endsWith("aux")) w = w.slice(0, -2) + "l";
  if (/[sx]$/.test(w)) w = w.slice(0, -1);
  if (w.length > 5 && w.endsWith("r")) w = w.slice(0, -1);
  if (w.length > 4 && w.endsWith("e")) w = w.slice(0, -1);
  if (w.length > 4 && w.endsWith("e")) w = w.slice(0, -1);
  if (w.length > 4 && w[w.length - 1] === w[w.length - 2]) w = w.slice(0, -1);
  return w;
}
export const fold = s => s.toLowerCase().replace(/œ/g, "oe").replace(/æ/g, "ae").normalize("NFD").replace(/[̀-ͯ]/g, "");
export function tokens(s) {
  return (fold(s).match(/[a-z0-9]+/g) || []).filter(w => (w.length > 1 || /\d/.test(w)) && !STOP.has(w)).map(stem);
}
// Everyday words -> words the CAE uses. Added terms count for less than the user's own (see SYN_W).
const SYN = { riche: "patrimoine fortune hauts revenus", etranger: "immigration immigres", migrant: "immigration immigres", chomeur: "chomage demandeurs emploi", patron: "employeurs entreprises", prof: "enseignants", professeur: "enseignants", ecole: "education eleves", eleve: "education scolaire", loyer: "logement locatif", maison: "logement", appartement: "logement", voiture: "automobile vehicule", essence: "carburant", medicament: "pharmaceutique", hopital: "sante soins", medecin: "sante soins", vieux: "seniors", retraite: "pensions", heritage: "successions transmission", smic: "salaire minimum", impot: "fiscalite prelevements", taxe: "fiscalite", ia: "intelligence artificielle", gafa: "plateformes numeriques", drogue: "cannabis", planete: "climat", rechauffement: "climatique climat", canicule: "chaleur climatique", inondation: "climatique risques", gaspillage: "efficacite depense", fonctionnaire: "fonction publique agents", pme: "petites entreprises", usine: "industrie industriel", vote: "institutions democratie", facs: "universite superieur", fac: "universite superieur", etudiant: "enseignement superieur", pgi: "pret garanti", pge: "pret garanti etat", cir: "credit impot recherche", femme: "egalite femmes hommes", facture: "energie prix", delocalisation: "relocalisation mondialisation", douane: "commerce international tarifs", guerre: "defense", armee: "defense", magasin: "commerces", boutique: "commerces", paysan: "agriculture agriculteurs", agriculteur: "agriculture", pauvre: "pauvrete", alloc: "allocation prestations", rsa: "revenu solidarite active pauvrete", trou: "deficit" };
export const SYNONYMS = new Map(Object.entries(SYN).map(([k, v]) => [stem(k), v.split(" ").map(stem)]));
const SYN_W = .35;
export class Engine {
  // meta: {docs:[{..}], chunkDoc:[], chunkPage:[], chunkLen:[]}, vocab: {term:id}, df, post (Uint16 pairs), off; tv/cv: Int8 LSA vectors
  constructor(o) {
    Object.assign(this, o); this.N = this.chunkDoc.length;
    this.avg = this.chunkLen.reduce((a, b) => a + b, 0) / this.N;
    this.cfg = { k1: 1.2, b: 0.6, wWord: 0.7, wSense: 0.3, wAsk: 1, rrf: 60, depth: 200, date: 0.04, half: 5, now: 2026.95, ...(o.cfg || {}) };
    // everyday questions attached to each publication (written once by an AI, used for ranking only, never shown)
    this.askP = new Map(); this.askL = (this.ask || []).map((t, d) => { const k = tokens(t), m = new Map(); k.forEach(x => m.set(x, (m.get(x) || 0) + 1)); m.forEach((f, x) => { if (!this.askP.has(x)) this.askP.set(x, []); this.askP.get(x).push([d, f]); }); return k.length; });
    this.askAvg = this.askL.reduce((a, b) => a + b, 0) / (this.askL.length || 1);
  }
  weights(q) { const W = new Map(); q.forEach(t => W.set(t, 1)); q.forEach(t => (SYNONYMS.get(t) || []).forEach(x => W.has(x) || (this.vocab.has(x) && W.set(x, SYN_W)))); return W; }
  bm25(q, ok) {
    const { k1, b } = this.cfg, S = new Float32Array(this.N);
    for (const [t, w] of this.weights(q)) {
      const id = this.vocab.get(t); if (id === undefined) continue;
      const df = this.off[id + 1] - this.off[id], idf = Math.log(1 + (this.N - df + .5) / (df + .5));
      for (let i = this.off[id]; i < this.off[id + 1]; i++) {
        const c = this.post[2 * i], tf = this.post[2 * i + 1];
        S[c] += w * idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * this.chunkLen[c] / this.avg));
      }
    }
    return this.top(S, ok);
  }
  sense(q, ok) {
    if (!this.tv) return [];
    const D = this.dim, v = new Float32Array(D); let n = 0;
    for (const [t, w] of this.weights(q)) {
      const id = this.vocab.get(t); if (id === undefined) continue;
      const df = this.off[id + 1] - this.off[id], idf = w * Math.log(this.N / df); n++;
      for (let j = 0; j < D; j++) v[j] += idf * this.tv[id * D + j] * this.ts[id];
    }
    if (!n) return [];
    const S = new Float32Array(this.N);
    for (let c = 0; c < this.N; c++) { let s = 0; for (let j = 0; j < D; j++) s += v[j] * this.cv[c * D + j]; S[c] = s; }
    return this.top(S, ok);
  }
  asked(q, ok) {
    const S = new Map(), n = this.askL.length;
    for (const t of new Set(q)) { const P = this.askP.get(t); if (!P) continue; const idf = Math.log(1 + (n - P.length + .5) / (P.length + .5));
      for (const [d, f] of P) if (!ok || ok(d)) S.set(d, (S.get(d) || 0) + idf * f * 2.2 / (f + 1.2 * (.5 + .5 * this.askL[d] / this.askAvg))); }
    return [...S].sort((a, b) => b[1] - a[1]).slice(0, 40);
  }
  top(S, ok) {
    const a = []; for (let c = 0; c < this.N; c++) if (S[c] > 0 && (!ok || ok(this.chunkDoc[c]))) a.push(c);
    return a.sort((x, y) => S[y] - S[x]).slice(0, this.cfg.depth).map(c => [c, S[c]]);
  }
  search(text, { ok, limit = 10 } = {}) {
    const q = tokens(text), known = q.filter(t => this.vocab.has(t) || this.askP.has(t)), uq = new Set(q);
    if (!known.length) return { q, known, results: [], weak: 2, coverage: 0 };
    const A = this.bm25(known, ok), B = this.sense(known, ok), C = this.asked(known, ok), { rrf, wWord, wSense, wAsk, date, half, now } = this.cfg;
    const R = new Map(), add = (L, w) => L.forEach(([c], i) => R.set(c, (R.get(c) || 0) + w / (rrf + i + 1)));
    add(A, wWord); add(B, wSense);
    const G = new Map(); [...R].sort((x, y) => y[1] - x[1]).forEach(([c, s]) => { const d = this.chunkDoc[c]; if (!G.has(d)) G.set(d, []); G.get(d).push([c, s]); });
    const askS = new Map(C.map(([d], i) => [d, wAsk / (rrf / 3 + i + 1)]));   // only 259 publications, so a steeper rank curve
    askS.forEach((_, d) => { if (!G.has(d)) G.set(d, [[this.docs[d].start, 0]]); });
    const res = [...G].map(([d, L]) => {
      let s = L[0][1] + .35 * (L[1]?.[1] || 0) + .15 * (L[2]?.[1] || 0) + .35 * (askS.get(d) || 0);
      const y = parseFloat((this.docs[d].date || "2013").slice(0, 4)) + .5; s *= 1 + date * Math.pow(.5, Math.max(0, now - y) / half);
      return { doc: d, score: s, chunks: L.map(x => x[0]) };
    }).sort((a, b) => b.score - a.score);
    // how much of the question is covered by the best passage, or by the everyday questions of the best publication
    const inC = new Set(), best = A.length ? A[0][0] : -1; uq.forEach(t => { const id = this.vocab.get(t); if (id !== undefined) for (let i = this.off[id]; i < this.off[id + 1]; i++) if (this.post[2 * i] === best) { inC.add(t); break; } });
    const askHit = C.length ? [...uq].filter(t => this.askP.get(t)?.some(x => x[0] === C[0][0])).length : 0;
    const cov = inC.size / uq.size, acov = askHit / uq.size, c = Math.max(cov, acov);
    const weak = c < .4 || (c <= .5 && acov < .34 && uq.size > 1) ? 2 : c <= .5 && uq.size > 1 ? 1 : 0;
    return { q, known, results: res.slice(0, limit), total: res.length, coverage: c, weak };
  }
}
