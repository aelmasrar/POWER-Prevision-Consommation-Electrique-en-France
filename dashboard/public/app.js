/* Dashboard POWER : carte plein écran des 12 régions, graphiques en surimpression.
   Données : data/meta.json et data/series.txt (produits par code/dashboard/construire_dashboard.py). */
{
const VIDE = 65535;
const REDUIT = matchMedia("(prefers-reduced-motion: reduce)").matches;
const DUREE = REDUIT ? 0 : 750;
const fr = new Intl.NumberFormat("fr-FR");
const f0 = v => Number.isFinite(v) ? fr.format(Math.round(v)) : "–";
const f1 = v => Number.isFinite(v) ? v.toLocaleString("fr-FR", {minimumFractionDigits: 1, maximumFractionDigits: 1}) : "–";
const f2 = v => Number.isFinite(v) ? v.toLocaleString("fr-FR", {minimumFractionDigits: 2, maximumFractionDigits: 2}) : "–";
const sg = v => !Number.isFinite(v) ? "–" : (v > 0 ? "+" : v < 0 ? "−" : "") + f1(Math.abs(v));
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const $ = id => document.getElementById(id);
const MOIS = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."];
const COUL_M = ["#a5a7ff", "#4fe0c8", "#ffb547"];
const NAT = "#7d8894", INK = "#eef2f6", MUTE = "#7d8894";
// vert (faible) -> jaune (moyen) -> rouge (fort), en passant par l'orange pour un dégradé régulier
const SPECTRE = d3.interpolateRgbBasis(["#22c97a", "#6fd86a", "#d4e05a", "#ffd166", "#ff9640", "#ff4d4d"]);

let D, NR, NM, NH, ND, REEL, PRED, NAT_P, JOUR, HEURE, jour0, moisJ, ouvreJ;
const S = {m: 0, mode: "conso", d0: 0, d1: 0, jours: "tous", heure: -1, zone: -1};
let R = null;

// ------------------------------------------------------------------ chargement
async function charger() {
  const txt = $("charge-txt"), barre = $("charge-barre");
  D = await (await fetch("data/meta.json")).json();
  const rep = await fetch("data/series.txt");
  const total = +rep.headers.get("Content-Length") || 0;
  const lecteur = rep.body.getReader();
  const morceaux = []; let recu = 0;
  for (;;) {
    const {done, value} = await lecteur.read();
    if (done) break;
    morceaux.push(value); recu += value.length;
    txt.textContent = `Chargement des données… ${f1(recu / 1e6)} Mo` + (total ? ` sur ${f1(total / 1e6)}` : "");
    if (total) barre.style.width = (recu / total * 100) + "%";
  }
  const b64 = await new Blob(morceaux).text();
  const brut = new Blob([Uint8Array.from(atob(b64.trim()), c => c.charCodeAt(0))]);
  const buf = await new Response(brut.stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  NR = D.regions.length; NM = D.modeles.length; NH = D.nH; ND = D.nD;
  let o = 0;
  const prend = (T, n) => { const a = new T(buf, o, n); o += n * T.BYTES_PER_ELEMENT; return a; };
  REEL = prend(Uint16Array, NR * NH);
  PRED = prend(Uint16Array, NM * NR * NH);
  NAT_P = prend(Uint16Array, NM * NH);
  JOUR = prend(Uint16Array, NH);
  HEURE = prend(Uint8Array, NH);
  jour0 = new Date(D.jour0 + "T00:00:00");
  moisJ = Array.from({length: ND}, (_, j) => dateJ(j).getMonth());
  ouvreJ = D.jours.sem.map((s, j) => s < 5 && !D.jours.ferie[j] ? 1 : 0);
  S.d1 = ND - 1;
}
const dateJ = j => new Date(jour0.getFullYear(), jour0.getMonth(), jour0.getDate() + j);
const fDate = j => dateJ(j).toLocaleDateString("fr-FR", {day: "numeric", month: "short", year: "numeric"});
const iso = j => { const d = dateJ(j); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`; };
const jourDe = s => Math.round((new Date(s + "T00:00:00") - jour0) / 864e5);

// ------------------------------------------------------------------ calculs
function calculer() {
  const z = () => ({n: 0, sae: 0, sse: 0, se: 0, sape: 0, sy: 0, syy: 0});
  const zone = () => ({reel: 0, norm: 0, nreel: 0, m: Array.from({length: NM}, z),
    hReel: new Float64Array(24), hNorm: new Float64Array(24), hN: new Float64Array(24),
    hErr: Array.from({length: NM}, () => new Float64Array(24)), hErrN: Array.from({length: NM}, () => new Float64Array(24))});
  const reg = Array.from({length: NR}, zone);
  const fra = zone(); fra.nat = Array.from({length: NM}, z);
  fra.natErr = Array.from({length: NM}, () => new Float64Array(24)); fra.natErrN = Array.from({length: NM}, () => new Float64Array(24));
  const long = S.d1 - S.d0 + 1, parJour = long > 14, nPts = parJour ? long : long * 24;
  const serie = () => ({reel: new Float64Array(nPts), n: new Float64Array(nPts), p: Array.from({length: NM}, () => new Float64Array(nPts)), np: Array.from({length: NM}, () => new Float64Array(nPts)), nat: Array.from({length: NM}, () => new Float64Array(nPts)), nn: Array.from({length: NM}, () => new Float64Array(nPts))});
  const ts = Array.from({length: NR + 1}, serie);
  const ajoute = (s, y, p) => { const e = p - y; s.n++; s.sae += Math.abs(e); s.sse += e * e; s.se += e; s.sape += Math.abs(e) / y; s.sy += y; s.syy += y * y; };
  const sumP = new Float64Array(NM), okP = new Array(NM);
  for (let i = 0; i < NH; i++) {
    const j = JOUR[i];
    if (j < S.d0 || j > S.d1) continue;
    const ouv = ouvreJ[j];
    if ((S.jours === "ouvres" && !ouv) || (S.jours === "repos" && ouv)) continue;
    const h = HEURE[i], mo = moisJ[j];
    const k = parJour ? j - S.d0 : (j - S.d0) * 24 + h;
    let sumR = 0, sumN = 0, okR = true;
    sumP.fill(0); okP.fill(true);
    for (let r = 0; r < NR; r++) {
      const y = REEL[r * NH + i];
      if (y === VIDE) { okR = false; okP.fill(false); continue; }
      const nm = D.normale[((r * 12 + mo) * 2 + ouv) * 24 + h];
      const g = reg[r];
      g.reel += y; g.norm += nm; g.nreel++;
      g.hReel[h] += y; g.hNorm[h] += nm; g.hN[h]++;
      sumR += y; sumN += nm;
      const t = ts[r]; t.reel[k] += y; t.n[k]++;
      for (let m = 0; m < NM; m++) {
        const p = PRED[(m * NR + r) * NH + i];
        if (p === VIDE) { okP[m] = false; continue; }
        sumP[m] += p;
        ajoute(g.m[m], y, p);
        g.hErr[m][h] += Math.abs(p - y) / y; g.hErrN[m][h]++;
        t.p[m][k] += p; t.np[m][k]++;
      }
    }
    if (!okR) continue;
    fra.reel += sumR; fra.norm += sumN; fra.nreel++;
    fra.hReel[h] += sumR; fra.hNorm[h] += sumN; fra.hN[h]++;
    const t = ts[NR]; t.reel[k] += sumR; t.n[k]++;
    for (let m = 0; m < NM; m++) {
      const pn = NAT_P[m * NH + i];
      if (!okP[m] || pn === VIDE) continue;
      ajoute(fra.m[m], sumR, sumP[m]);
      ajoute(fra.nat[m], sumR, pn * 2);
      fra.hErr[m][h] += Math.abs(sumP[m] - sumR) / sumR; fra.hErrN[m][h]++;
      fra.natErr[m][h] += Math.abs(pn * 2 - sumR) / sumR; fra.natErrN[m][h]++;
      t.p[m][k] += sumP[m]; t.np[m][k]++;
      t.nat[m][k] += pn * 2; t.nn[m][k]++;
    }
  }
  R = {reg, fra, ts, parJour, nPts};
}
const met = s => {
  if (!s || !s.n) return {n: 0, mae: NaN, rmse: NaN, mape: NaN, biaisPct: NaN, r2: NaN};
  const vt = s.syy - s.sy * s.sy / s.n;
  return {n: s.n, mae: s.sae / s.n, rmse: Math.sqrt(s.sse / s.n), mape: s.sape / s.n * 100, biais: s.se / s.n, biaisPct: s.se / s.sy * 100, r2: 1 - s.sse / vt};
};
const Z = z => z < 0 ? R.fra : R.reg[z];
// valeur colorée pour une zone, sur la période ou à une heure de la journée type
function valeur(z, mode = S.mode, h = S.heure) {
  const g = Z(z);
  const pop = z < 0 ? D.regions.reduce((a, r) => a + r.pop, 0) : D.regions[z].pop;
  if (mode === "erreur") {
    if (h < 0) return met(g.m[S.m]).mape;
    return g.hErrN[S.m][h] ? g.hErr[S.m][h] / g.hErrN[S.m][h] * 100 : NaN;
  }
  const reel = h < 0 ? g.reel : g.hReel[h], norm = h < 0 ? g.norm : g.hNorm[h], n = h < 0 ? g.nreel : g.hN[h];
  if (!n) return NaN;
  if (mode === "normale") return (reel / norm - 1) * 100;
  if (mode === "conso") return reel / n;   // MW
  return reel / n * 1e6 / (pop * 1000);   // W par habitant
}
// échelle : du plus bas (vert) au plus haut (rouge) parmi les régions, sur toutes les heures quand on anime la journée
function domaine() {
  const v = [];
  for (let r = 0; r < NR; r++) {
    if (S.heure < 0) v.push(valeur(r, S.mode, -1));
    else for (let h = 0; h < 24; h++) v.push(valeur(r, S.mode, h));
  }
  const ok = v.filter(Number.isFinite);
  if (!ok.length) return [0, 1];
  let [a, b] = d3.extent(ok);
  if (S.mode === "normale") { const m = Math.max(Math.abs(a), Math.abs(b), 2); return [-m, m]; }
  if (b - a < 1e-6) b = a + 1;
  return [a, b];
}
const fmtMW = v => Math.abs(v) >= 10000 ? f1(v / 1000) + " GW" : f0(v) + " MW";
const fmtMode = v => S.mode === "normale" ? sg(v) + " %" : S.mode === "habitant" ? f0(v) + " W" : S.mode === "conso" ? fmtMW(v) : f1(v) + " %";

// ------------------------------------------------------------------ carte
let proj, chemin, svg, monde, zoom, feats, couleur;
function construireCarte() {
  svg = d3.select("#carte");
  feats = D.geo.features;
  const defs = svg.append("defs");
  monde = svg.append("g").attr("class", "monde");
  // halo lumineux : un trait large et transparent sous chaque région (pas de filtre, le zoom reste fluide)
  monde.append("g").attr("class", "halos");
  monde.append("g").attr("class", "regions");
  monde.append("g").attr("class", "etiq");
  zoom = d3.zoom().scaleExtent([1, 8]).on("zoom", ev => {
    monde.attr("transform", ev.transform);
    monde.selectAll(".etiq g").attr("transform", d => `translate(${d.x},${d.y}) scale(${(d.z === S.zone ? 1.8 : 1) / ev.transform.k})`);
  });
  svg.call(zoom).on("wheel.zoom", null).on("dblclick.zoom", null);
  svg.on("click", ev => { if (ev.target === svg.node()) choisir(-1); });
  const ro = new ResizeObserver(placer); ro.observe(svg.node());
}
function zoneVisible() {
  const W = innerWidth, H = innerHeight, etroit = W < 900;
  if (etroit) { const haut = $("zone").offsetHeight + 30; return [[14, haut], [W - 14, Math.max(haut + 100, H - 262)]]; }
  const ouvert = !document.body.classList.contains("replie");
  const droite = ouvert ? 560 : 300, gauche = Math.min(360, W * 0.22);
  return [[gauche, 130], [Math.max(gauche + 200, W - droite), H - 150]];
}
function placer() {
  const box = zoneVisible();
  proj = d3.geoConicConformal().center([2.4, 46.6]).parallels([44, 49]).fitExtent(box, {type: "FeatureCollection", features: feats.filter(f => f.properties.code !== "COR")});
  chemin = d3.geoPath(proj);
  svg.classed("petit", box[1][0] - box[0][0] < 520);
  const tout = {type: "FeatureCollection", features: feats};
  const dTout = chemin(tout);
  monde.select(".halos").selectAll("path").data(feats.filter(f => idx(f) >= 0), f => f.properties.code).join("path")
    .attr("class", "halo").attr("d", chemin).attr("stroke", f => f.__c || "#334");
  const reg = monde.select(".regions").selectAll("path").data(feats, f => f.properties.code).join("path")
    .attr("d", chemin)
    .attr("class", f => idx(f) >= 0 ? "reg" : "reg hors")
    .attr("tabindex", f => idx(f) >= 0 ? 0 : null)
    .attr("role", f => idx(f) >= 0 ? "button" : null)
    .attr("fill", f => idx(f) >= 0 ? (f.__c || "#334") : null).attr("stroke", f => idx(f) >= 0 ? (f.__c || "#334") : null);
  reg.on("mousemove", (ev, f) => bulle(ev, f)).on("mouseleave", () => { $("bulle").style.opacity = 0; })
    .on("click", (ev, f) => { ev.stopPropagation(); const z = idx(f); if (z >= 0) choisir(S.zone === z ? -1 : z); })
    .on("keydown", (ev, f) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); const z = idx(f); if (z >= 0) choisir(S.zone === z ? -1 : z); } });
  const etiq = feats.filter(f => idx(f) >= 0).map(f => {
    let [x, y] = chemin.centroid(f);
    const d = DECALE[f.properties.code] || [0, 0];
    return {f, z: idx(f), x: x + d[0], y: y + d[1]};
  });
  const g = monde.select(".etiq").selectAll("g").data(etiq, d => d.z).join(e => {
    const gg = e.append("g");
    gg.append("text").attr("class", "n").attr("y", -6);
    gg.append("text").attr("class", "val").attr("y", 13);
    return gg;
  });
  const t = d3.zoomTransform(svg.node());
  g.attr("transform", d => `translate(${d.x},${d.y}) scale(${(d.z === S.zone ? 1.8 : 1) / t.k})`);
  g.select(".n").text(d => D.regions[d.z].etiq);
  colorer(false);
  if (S.zone >= 0) zoomer(S.zone, false);
}
const idx = f => D.regions.findIndex(r => r.code === f.properties.code);
const DECALE = {IDF: [0, 2], CVL: [-4, 10], PAC: [6, 4], NOR: [8, 6], HDF: [4, 10], GES: [14, 0], BRE: [10, 2], PDL: [-2, 4]};

function colorer(anime = true) {
  if (!R || !chemin) return;
  const dom = domaine();
  couleur = fnCouleur(dom);
  const sel = monde.select(".regions").selectAll("path.reg:not(.hors)");
  sel.each(function (f) { f.__c = couleur(valeur(idx(f))); })
    .classed("eteinte", f => S.zone >= 0 && idx(f) !== S.zone)
    .attr("aria-label", f => `${D.regions[idx(f)].nom} : ${fmtMode(valeur(idx(f)))}`);
  (anime ? sel.transition().duration(DUREE).ease(d3.easeCubicInOut) : sel).attr("fill", f => f.__c).attr("stroke", f => d3.color(f.__c).brighter(0.6).formatHex());
  const halos = monde.select(".halos").selectAll("path").classed("eteinte", f => S.zone >= 0 && idx(f) !== S.zone).classed("sel", f => idx(f) === S.zone);
  (anime ? halos.transition().duration(DUREE).ease(d3.easeCubicInOut) : halos).attr("stroke", f => f.__c);
  monde.selectAll(".etiq g").each(function (d) {
    const v = valeur(d.z);
    d3.select(this).select(".val").text(fmtMode(v));
  }).style("opacity", d => S.zone >= 0 && d.z !== S.zone ? 0 : 1);
  legende(dom);
}
const fnCouleur = dom => v => Number.isFinite(v) ? SPECTRE(Math.max(0, Math.min(1, (v - dom[0]) / (dom[1] - dom[0])))) : "#3a434c";
function legende(dom) {
  const titres = {conso: "Conso moyenne de la région", normale: "Conso par rapport à la normale 2013-2021", habitant: "Conso moyenne par habitant", erreur: `Erreur de ${D.modeles[S.m].nom} (MAPE)`};
  const bas = {conso: "faible", normale: "plus faible que d'habitude", habitant: "faible", erreur: "précis"};
  const haut = {conso: "élevée", normale: "plus forte que d'habitude", habitant: "forte", erreur: "se trompe"};
  const stops = d3.range(0, 1.001, 0.1).map(t => SPECTRE(t)).join(",");
  const quand = S.heure < 0 ? "" : ` · à ${S.heure} h`;
  $("legende").innerHTML = `<b>${esc(titres[S.mode])}</b>${esc(quand)}<div class="barre" style="background:linear-gradient(90deg,${stops})"></div><div class="bornes num"><span>${esc(fmtMode(dom[0]))}</span><span>${esc(fmtMode((dom[0] + dom[1]) / 2))}</span><span>${esc(fmtMode(dom[1]))}</span></div><div class="bornes"><span>${esc(bas[S.mode])}</span><span>${esc(haut[S.mode])}</span></div>`;
}
function bulle(ev, f) {
  const b = $("bulle"), z = idx(f);
  if (z < 0) b.innerHTML = "<b>Corse</b><br>Hors périmètre : RTE ne publie pas de conso régionale ici";
  else {
    const g = R.reg[z];
    const l = D.modeles.map((m, i) => { const s = met(g.m[i]); return `<tr><td><span class="pastille" style="background:${COUL_M[i]}"></span> ${esc(m.nom)}</td><td>${f1(s.mape)} %</td><td>${f0(s.mae)}</td><td>${sg(s.biaisPct)} %</td></tr>`; }).join("");
    b.innerHTML = `<b>${esc(D.regions[z].nom)}</b><br>${f0(g.reel / g.nreel)} MW en moyenne · ${sg(valeur(z, "normale", -1))} % par rapport à la normale<table><tr><th>Modèle</th><th>MAPE</th><th>MAE MW</th><th>Biais</th></tr>${l}</table>`;
  }
  let x = ev.clientX + 16, y = ev.clientY + 16;
  if (x + 300 > innerWidth) x = ev.clientX - 310;
  if (y + 150 > innerHeight) y = ev.clientY - 160;
  b.style.left = x + "px"; b.style.top = y + "px"; b.style.opacity = 1;
}
function zoomer(z, anime = true) {
  const W = innerWidth;
  let t = d3.zoomIdentity;
  if (z >= 0) {
    const f = feats.find(ff => ff.properties.code === D.regions[z].code);
    const [[x0, y0], [x1, y1]] = chemin.bounds(f);
    const [[a0, b0], [a1, b1]] = zoneVisible();
    const k = Math.min(8, 0.8 / Math.max((x1 - x0) / (a1 - a0), (y1 - y0) / (b1 - b0)));
    const cx = (a0 + a1) / 2, cy = (b0 + b1) / 2;
    t = d3.zoomIdentity.translate(cx, cy).scale(k).translate(-(x0 + x1) / 2, -(y0 + y1) / 2);
  }
  (anime && DUREE ? svg.transition().duration(1100).ease(d3.easeCubicInOut) : svg).call(zoom.transform, t);
}
function choisir(z) {
  S.zone = z;
  zoomer(z);
  colorer();
  majZone();
  if (!document.body.classList.contains("replie")) majGraphes();
}

// ------------------------------------------------------------------ panneau zone
function compte(el, cible, fmt) {
  const avant = el.__v;
  el.__v = cible;
  if (!Number.isFinite(avant) || !Number.isFinite(cible) || !DUREE) { el.textContent = fmt(cible); return; }
  d3.select(el).transition().duration(DUREE).tween("text", () => { const i = d3.interpolateNumber(avant, cible); return t => { el.textContent = fmt(i(t)); }; });
}
function majZone() {
  const z = S.zone, g = Z(z);
  $("zone-nom").textContent = z < 0 ? "France" : D.regions[z].nom;
  $("retour").hidden = z < 0;
  const jr = {tous: "", ouvres: " · jours ouvrés", repos: " · week-ends et fériés"}[S.jours];
  const qui = z < 0 ? "12 régions (sans la Corse)" : f1(D.regions[z].pop / 1000) + " M habitants";
  $("zone-sous").textContent = `${qui} · du ${fDate(S.d0)} au ${fDate(S.d1)}${jr}`;
  const h = S.heure;
  const conso = h < 0 ? g.reel / g.nreel : g.hReel[h] / g.hN[h];
  compte($("k-conso"), conso, v => v >= 10000 ? f1(v / 1000) + " GW" : f0(v) + " MW");
  const n = valeur(z, "normale", h);
  compte($("k-norm"), n, v => sg(v) + " %");
  $("k-norm").style.color = n > 1 ? "#ff6b6b" : n < -1 ? "#4fe08f" : INK;
  compte($("k-err"), valeur(z, "erreur", h), v => f1(v) + " %");
  let lab = `Erreur ${D.modeles[S.m].nom}` + (h < 0 ? "" : ` à ${h} h`);
  if (z < 0) {
    const nat = h < 0 ? met(R.fra.nat[S.m]).mape : (R.fra.natErrN[S.m][h] ? R.fra.natErr[S.m][h] / R.fra.natErrN[S.m][h] * 100 : NaN);
    lab += ` · national ${f1(nat)}\u00a0%`;
  }
  $("k-err-l").textContent = lab;
}

// ------------------------------------------------------------------ graphiques
const CARTONS = [
  {id: "serie", titre: "Réel et prévu"},
  {id: "heure", titre: "Erreur selon l'heure"},
  {id: "modeles", titre: "Les trois modèles"},
  {id: "duel", titre: "National ou régional ?"},
  {id: "classement", titre: "Classement des régions"},
  {id: "grille", titre: "Erreur par région et par modèle"},
  {id: "shap", titre: "Ce qui pèse le plus dans les prévisions (SHAP)"},
];
function construireGraphes() {
  $("rail").innerHTML = CARTONS.map((c, i) => `<article class="carton" id="c-${c.id}"><h2>${esc(c.titre)}</h2><div class="sous" id="s-${c.id}"></div><div class="corps" id="b-${c.id}"></div></article>`).join("");
  const rail = $("rail");
  const pas = () => rail.querySelector(".carton").offsetWidth + 14;
  $("prec").addEventListener("click", () => rail.scrollBy({left: -pas(), behavior: REDUIT ? "auto" : "smooth"}));
  $("suiv").addEventListener("click", () => rail.scrollBy({left: pas(), behavior: REDUIT ? "auto" : "smooth"}));
  rail.tabIndex = 0;
  rail.addEventListener("keydown", e => { if (e.key === "ArrowRight") $("suiv").click(); if (e.key === "ArrowLeft") $("prec").click(); });
  const ro = new ResizeObserver(() => { if (R && !document.body.classList.contains("replie")) majGraphes(); }); ro.observe(rail);
}
function svgDans(id) {
  const b = $("b-" + id);
  b.innerHTML = "";
  const s = d3.select(b).append("svg");
  const w = b.clientWidth, h = Math.max(id === "frise" ? 30 : 120, b.clientHeight - 4);
  s.attr("viewBox", `0 0 ${w} ${h}`).attr("height", h);
  return {s, w, h};
}
function trace(sel) {   // le tracé se dessine de gauche à droite
  if (!DUREE) return;
  sel.each(function () { const L = this.getTotalLength(); d3.select(this).attr("stroke-dasharray", `${L} ${L}`).attr("stroke-dashoffset", L).transition().duration(1100).ease(d3.easeCubicOut).attr("stroke-dashoffset", 0).on("end", function () { d3.select(this).attr("stroke-dasharray", null); }); });
}
function axeY(s, y, x0, x1, fmt) {
  const g = s.append("g").attr("class", "grille");
  y.ticks(4).forEach(v => { g.append("line").attr("x1", x0).attr("x2", x1).attr("y1", y(v)).attr("y2", y(v)); s.append("text").attr("x", x0 - 6).attr("y", y(v) + 4).attr("text-anchor", "end").text(fmt(v)); });
}

function grSerie() {
  const {s, w, h} = svgDans("serie");
  const mg = {l: 40, r: 8, t: 6, b: 20};
  const z = S.zone, t = R.ts[z < 0 ? NR : z], m = S.m, n = R.nPts;
  const moy = (a, c) => Array.from(a, (v, k) => c[k] ? v / c[k] / 1000 : NaN);
  const reel = moy(t.reel, t.n), pr = moy(t.p[m], t.np[m]), nat = z < 0 ? moy(t.nat[m], t.nn[m]) : null;
  const tous = reel.concat(pr, nat || []).filter(Number.isFinite);
  $("s-serie").innerHTML = `GW, ${R.parJour ? "moyenne par jour" : "heure par heure"} · <span style="color:${INK}">réel</span> · <span style="color:${COUL_M[m]}">${esc(D.modeles[m].nom)}${z < 0 ? ", somme des 12 régions" : ""}</span>${nat ? ` · <span style="color:${NAT}">national</span>` : ""}`;
  if (!tous.length) return;
  const x = d3.scaleLinear().domain([0, n]).range([mg.l, w - mg.r]);
  const y = d3.scaleLinear().domain(d3.extent(tous)).nice().range([h - mg.b, mg.t]);
  axeY(s, y, mg.l, w - mg.r, v => f0(v));
  const nb = Math.max(2, Math.min(6, Math.floor(w / 80)));
  const ticks = R.parJour ? d3.ticks(0, n - 1, nb).map(Math.round) : d3.range(0, n, 24 * Math.max(1, Math.ceil(n / 24 / nb)));
  ticks.forEach(k => { const jj = S.d0 + (R.parJour ? k : Math.floor(k / 24)); s.append("text").attr("x", x(k)).attr("y", h - 4).attr("text-anchor", "middle").text(dateJ(jj).toLocaleDateString("fr-FR", R.parJour && n > 120 ? {month: "short", year: "2-digit"} : {day: "numeric", month: "short"})); });
  const ligne = d3.line().defined(Number.isFinite).x((_, k) => x(k + 0.5)).y(v => y(v)).curve(d3.curveMonotoneX);
  const aire = d3.area().defined(Number.isFinite).x((_, k) => x(k + 0.5)).y0(h - mg.b).y1(v => y(v)).curve(d3.curveMonotoneX);
  const gid = "gr" + Math.random().toString(36).slice(2);
  const lg = s.append("defs").append("linearGradient").attr("id", gid).attr("x1", 0).attr("y1", 0).attr("x2", 0).attr("y2", 1);
  lg.append("stop").attr("offset", 0).attr("stop-color", COUL_M[m]).attr("stop-opacity", 0.28);
  lg.append("stop").attr("offset", 1).attr("stop-color", COUL_M[m]).attr("stop-opacity", 0);
  s.append("path").datum(pr).attr("fill", `url(#${gid})`).attr("d", aire);
  if (nat) trace(s.append("path").datum(nat).attr("fill", "none").attr("stroke", NAT).attr("stroke-width", 1.3).attr("stroke-dasharray", "3 3").attr("d", ligne));
  trace(s.append("path").datum(reel).attr("fill", "none").attr("stroke", INK).attr("stroke-width", 1.6).attr("d", ligne));
  trace(s.append("path").datum(pr).attr("fill", "none").attr("stroke", COUL_M[m]).attr("stroke-width", 1.6).attr("d", ligne));
}
function grHeure() {
  const {s, w, h} = svgDans("heure");
  const mg = {l: 38, r: 96, t: 8, b: 20};
  const g = Z(S.zone);
  const series = D.modeles.map((_, m) => d3.range(24).map(hh => g.hErrN[m][hh] ? g.hErr[m][hh] / g.hErrN[m][hh] * 100 : NaN));
  const natH = S.zone < 0 ? d3.range(24).map(hh => g.natErrN[S.m][hh] ? g.natErr[S.m][hh] / g.natErrN[S.m][hh] * 100 : NaN) : [];
  const vals = series.flat().concat(natH).filter(Number.isFinite);
  $("s-heure").textContent = "MAPE selon l'heure de Paris, " + (S.zone < 0 ? `France · pointillés : ${D.modeles[S.m].nom} national` : D.regions[S.zone].nom);
  if (!vals.length) return;
  const x = d3.scaleLinear().domain([0, 23]).range([mg.l, w - mg.r]);
  const y = d3.scaleLinear().domain([0, d3.max(vals)]).nice().range([h - mg.b, mg.t]);
  axeY(s, y, mg.l, w - mg.r, v => f0(v) + " %");
  [0, 4, 8, 12, 16, 20].forEach(hh => s.append("text").attr("x", x(hh)).attr("y", h - 4).attr("text-anchor", "middle").text(hh + " h"));
  if (S.heure >= 0) s.append("line").attr("x1", x(S.heure)).attr("x2", x(S.heure)).attr("y1", mg.t).attr("y2", h - mg.b).attr("stroke", "#f4d35e").attr("stroke-width", 1.5).attr("stroke-dasharray", "2 3");
  const ligne = d3.line().defined(Number.isFinite).x((_, k) => x(k)).y(v => y(v)).curve(d3.curveMonotoneX);
  const etiq = [];
  series.forEach((sr, m) => {
    trace(s.append("path").datum(sr).attr("fill", "none").attr("stroke", COUL_M[m]).attr("stroke-width", m === S.m ? 2.6 : 1.3).attr("opacity", m === S.m ? 1 : 0.65).attr("d", ligne));
    const last = sr.map((v, k) => [k, v]).filter(p => Number.isFinite(p[1])).pop();
    if (last) etiq.push({m, x: x(last[0]) + 6, y: y(last[1]) + 4});
  });
  if (S.zone < 0) {
    const nat = d3.range(24).map(hh => g.natErrN[S.m][hh] ? g.natErr[S.m][hh] / g.natErrN[S.m][hh] * 100 : NaN);
    trace(s.append("path").datum(nat).attr("fill", "none").attr("stroke", NAT).attr("stroke-width", 1.6).attr("stroke-dasharray", "4 3").attr("d", ligne));
    const last = nat.map((v, k) => [k, v]).filter(p => Number.isFinite(p[1])).pop();
    if (last) etiq.push({m: -1, x: x(last[0]) + 6, y: y(last[1]) + 4});
  }
  etiq.sort((a, b) => a.y - b.y);
  for (let k = 1; k < etiq.length; k++) etiq[k].y = Math.max(etiq[k].y, etiq[k - 1].y + 14);
  etiq.forEach(e => s.append("text").attr("x", e.x).attr("y", e.y).attr("fill", e.m < 0 ? NAT : COUL_M[e.m]).attr("font-weight", 600).text(e.m < 0 ? D.modeles[S.m].nom + " nat." : D.modeles[e.m].nom));
}
function grModeles() {
  const fr0 = S.zone < 0, g = Z(S.zone);
  // en France : chaque modèle en régional (somme des 12) et en national ; en région : régional seul
  const lignes = D.modeles.flatMap((m, i) => fr0
    ? [{i, nom: m.nom, archi: "régional", s: met(g.m[i])}, {i, nom: m.nom, archi: "national", s: met(g.nat[i])}]
    : [{i, nom: m.nom, archi: "", s: met(g.m[i])}]);
  const best = (k, f) => { const v = lignes.map(x => f ? f(x.s[k]) : x.s[k]); const t = k === "r2" ? Math.max(...v) : Math.min(...v); return v.map(x => x === t); };
  const b = {mae: best("mae"), rmse: best("rmse"), mape: best("mape"), biais: best("biaisPct", Math.abs), r2: best("r2")};
  $("s-modeles").textContent = `${fr0 ? "France" : D.regions[S.zone].nom} · ${f0(lignes[0].s.n)} heures notées · en vert : le meilleur`;
  $("b-modeles").innerHTML = `<table class="met"><thead><tr><th>Modèle</th><th>MAE</th><th>RMSE</th><th>MAPE</th><th>Biais</th><th>R²</th></tr></thead><tbody>` +
    lignes.map((l, k) => `<tr class="${l.archi === "national" ? "nat" : ""}"><td><span class="pastille" style="background:${COUL_M[l.i]}"></span> ${esc(l.nom)}${l.archi ? ` <span class="archi">${l.archi}</span>` : ""}</td><td class="num ${b.mae[k] ? "best" : ""}">${f0(l.s.mae)}</td><td class="num ${b.rmse[k] ? "best" : ""}">${f0(l.s.rmse)}</td><td class="num ${b.mape[k] ? "best" : ""}">${f2(l.s.mape)} %</td><td class="num ${b.biais[k] ? "best" : ""}">${sg(l.s.biaisPct)} %</td><td class="num ${b.r2[k] ? "best" : ""}">${f2(l.s.r2)}</td></tr>`).join("") +
    `</tbody></table><div class="cle" style="margin-top:8px">${fr0 ? "Régional : 12 prévisions additionnées · national : un modèle sur la météo France · " : "Le modèle national ne prévoit que la France · "}MAE et RMSE en MW · biais : prévu − réel</div>`;
}
const METRIQUES = [
  {id: "mae", nom: "MAE", f: s => s.mae, fmt: v => f0(v) + " MW"},
  {id: "rmse", nom: "RMSE", f: s => s.rmse, fmt: v => f0(v) + " MW"},
  {id: "mape", nom: "MAPE", f: s => s.mape, fmt: v => f2(v) + " %"},
  {id: "biais", nom: "Biais", f: s => Math.abs(s.biaisPct), fmt: (v, s) => sg(s.biaisPct) + " %"},
];
let duelM = "mae";
function grDuel() {
  const M = METRIQUES.find(x => x.id === duelM);
  const rows = D.modeles.map((m, i) => { const sn = met(R.fra.nat[i]), sr = met(R.fra.m[i]); return {m, i, sn, sr, nat: M.f(sn), reg: M.f(sr)}; });
  const max = Math.max(1e-9, ...rows.flatMap(r => [r.nat, r.reg]).filter(Number.isFinite));
  $("s-duel").textContent = `France, mêmes heures · à droite : de combien ${duelM === "biais" ? "le biais" : "l'erreur"} baisse en prévoyant région par région`;
  const choix = `<div class="seg mini" role="radiogroup" aria-label="Mesure">${METRIQUES.map(x => `<input type="radio" name="duel-m" id="duel-${x.id}" value="${x.id}" ${x.id === duelM ? "checked" : ""}><label for="duel-${x.id}">${x.nom}</label>`).join("")}</div>`;
  const html = choix + `<div class="cle"><span style="color:${NAT}">■ national</span><span style="color:${INK}">■ régional (12 prévisions additionnées)</span></div><div class="duel">` +
    rows.map(r => { const g = (1 - r.reg / r.nat) * 100; return `<div class="l"><div><span class="pastille" style="background:${COUL_M[r.i]}"></span> ${esc(r.m.nom)}</div><div class="bs"><div class="b num" data-w="${r.nat / max * 100}" style="width:0;background:${NAT}">${esc(M.fmt(r.nat, r.sn))}</div><div class="b num" data-w="${r.reg / max * 100}" style="width:0;background:${INK}">${esc(M.fmt(r.reg, r.sr))}</div></div><div class="g num" style="color:${g > 0 ? "#6fd49a" : "#ff7a6b"}">${Number.isFinite(g) ? (g > 0 ? "−" : "+") + f0(Math.abs(g)) + " %" : "–"}</div></div>`; }).join("") + "</div>";
  $("b-duel").innerHTML = html;
  $("b-duel").querySelectorAll("input[name=duel-m]").forEach(e => e.addEventListener("change", () => { duelM = e.value; grDuel(); }));
  requestAnimationFrame(() => $("b-duel").querySelectorAll("[data-w]").forEach(e => { e.style.width = e.dataset.w + "%"; }));
}
function grClassement() {
  const v = D.regions.map((r, z) => ({z, v: valeur(z)})).filter(d => Number.isFinite(d.v)).sort((a, b) => b.v - a.v);
  const dom = domaine(), couleur = fnCouleur(dom);
  const mx = Math.max(...v.map(d => Math.abs(d.v)), 1e-9);
  const plage = S.mode === "normale" ? mx : (dom[1] || 1);
  $("s-classement").textContent = ({conso: "Conso moyenne", normale: "Écart à la normale", habitant: "Conso par habitant", erreur: `Erreur de ${D.modeles[S.m].nom}`})[S.mode] + (S.heure < 0 ? "" : ` à ${S.heure} h`) + " · cliquer pour zoomer";
  $("b-classement").innerHTML = v.map(d => `<div class="rang" data-z="${d.z}" role="button" tabindex="0"><span>${esc(D.regions[d.z].etiq)}</span><span><div class="b" data-w="${Math.abs(d.v) / plage * 100}" style="width:0;background:${couleur(d.v)}"></div></span><span class="x num">${esc(fmtMode(d.v))}</span></div>`).join("");
  $("b-classement").querySelectorAll(".rang").forEach(e => {
    const go = () => choisir(+e.dataset.z);
    e.addEventListener("click", go); e.addEventListener("keydown", ev => { if (ev.key === "Enter") go(); });
  });
  requestAnimationFrame(() => $("b-classement").querySelectorAll("[data-w]").forEach(e => { e.style.width = e.dataset.w + "%"; }));
}
function grGrille() {
  const vals = D.regions.map((_, z) => D.modeles.map((__, m) => met(R.reg[z].m[m]).mape));
  const ok = vals.flat().filter(Number.isFinite);
  const [a, b] = ok.length ? d3.extent(ok) : [0, 1];
  const c = v => SPECTRE((v - a) / ((b - a) || 1));
  $("s-grille").textContent = "MAPE de chaque modèle dans chaque région · vert : précis, rouge : se trompe";
  $("b-grille").innerHTML = `<div class="grille-err"><div></div>${D.modeles.map((m, i) => `<div class="h"><span class="pastille" style="background:${COUL_M[i]}"></span> ${esc(m.nom)}</div>`).join("")}` +
    D.regions.map((r, z) => `<div class="r">${esc(r.etiq)}</div>` + vals[z].map(v => `<div class="num" style="background:${Number.isFinite(v) ? c(v) : "#333"};color:#0a0d11">${f1(v)} %</div>`).join("")).join("") + "</div>";
}
let friseFr = null;
function grFrise() {
  const {s, w, h} = svgDans("frise");
  if (!friseFr) {
    const tot = new Float64Array(ND), n = new Float64Array(ND), couv = new Uint8Array(ND);
    for (let i = 0; i < NH; i++) {
      let sm = 0, ok = true;
      for (let r = 0; r < NR; r++) { const y = REEL[r * NH + i]; if (y === VIDE) { ok = false; break; } sm += y; }
      if (ok) { tot[JOUR[i]] += sm; n[JOUR[i]]++; }
      if (PRED[i] !== VIDE) couv[JOUR[i]] = 1;
    }
    friseFr = {v: Array.from(tot, (x, k) => n[k] ? x / n[k] / 1000 : NaN), couv};
  }
  $("s-frise").textContent = "Conso France 2022-2024 · glisser pour choisir la période";
  const mg = {l: 4, r: 4, t: 4, b: 18};
  const x = d3.scaleLinear().domain([0, ND]).range([mg.l, w - mg.r]);
  const y = d3.scaleLinear().domain(d3.extent(friseFr.v)).nice().range([h - mg.b, mg.t]);
  const aire = d3.area().defined(Number.isFinite).x((_, k) => x(k + 0.5)).y0(h - mg.b).y1(v => y(v));
  const gid = "fr" + Math.random().toString(36).slice(2);
  const lg = s.append("defs").append("linearGradient").attr("id", gid).attr("x1", 0).attr("y1", 0).attr("x2", 0).attr("y2", 1);
  lg.append("stop").attr("offset", 0).attr("stop-color", "#ff4d4d").attr("stop-opacity", 0.30);
  lg.append("stop").attr("offset", 0.5).attr("stop-color", "#ffd166").attr("stop-opacity", 0.10);
  lg.append("stop").attr("offset", 1).attr("stop-color", "#22c97a").attr("stop-opacity", 0.0);
  s.append("path").datum(friseFr.v).attr("fill", `url(#${gid})`).attr("stroke", "rgba(255,255,255,.75)").attr("stroke-width", 0.7).attr("d", aire);
  s.append("g").selectAll("rect").data(Array.from(friseFr.couv).map((c, k) => c ? k : -1).filter(k => k >= 0)).join("rect")
    .attr("x", k => x(k)).attr("width", Math.max(1, x(1) - x(0))).attr("y", h - mg.b + 2).attr("height", 1.5).attr("fill", INK).attr("opacity", 0.45);
  [2022, 2023, 2024].forEach(a => [0, 6].forEach(mo => { const k = jourDe(`${a}-${String(mo + 1).padStart(2, "0")}-01`); s.append("text").attr("x", x(k) + 2).attr("y", h - 2).text(mo === 0 ? String(a) : MOIS[mo]).attr("fill", mo === 0 ? INK : MUTE); }));
  const brosse = d3.brushX().extent([[mg.l, mg.t], [w - mg.r, h - mg.b]]).on("end", ev => {
    if (!ev.sourceEvent) return;
    if (!ev.selection) { poserPeriode(0, ND - 1, "tout"); return; }
    const [a, b] = ev.selection.map(x.invert);
    poserPeriode(Math.max(0, Math.floor(a)), Math.min(ND - 1, Math.max(Math.floor(a), Math.ceil(b) - 1)), "");
  });
  const gb = s.append("g").call(brosse).call(brosse.move, [x(S.d0), x(S.d1 + 1)]);
  gb.select(".selection").attr("fill", "#fff").attr("fill-opacity", 0.06).attr("stroke", "rgba(255,255,255,.5)").attr("stroke-width", 0.8);
}
const NOMS_VAR = {lag_48h: "Conso il y a 48 h", lag_168h: "Conso il y a 7 jours", moy_7j_48h: "Conso moyenne des 7 derniers jours",
  temperature_c: "Température", temp_moy_24h: "Température lissée 24 h", temp_moy_72h: "Température lissée 72 h",
  humidite_pct: "Humidité", vent_ms: "Vent", rayonnement_wm2: "Rayonnement solaire", ensoleillement_min: "Ensoleillement",
  precipitation_mm: "Pluie", heure: "Heure", jour_semaine: "Jour de la semaine", jour_annee: "Jour de l'année", mois: "Mois",
  est_weekend: "Week-end", est_ferie: "Jour férié", est_pont: "Pont", vacances_zone_a: "Vacances zone A",
  vacances_zone_b: "Vacances zone B", vacances_zone_c: "Vacances zone C", vacances_region: "Vacances de la région",
  nb_zones_vacances: "Zones en vacances", periode_noel: "Semaine de Noël", fin_annee: "Fin d'année",
  evt_energie: "Crise de l'énergie", evt_sanitaire: "Covid (confinements)", region: "Région"};
const FAMILLE = v => v.startsWith("lag_") || v.startsWith("moy_") ? ["Passé de la conso", "#a5a7ff"]
  : ["temperature_c", "temp_moy_24h", "temp_moy_72h", "humidite_pct", "vent_ms", "rayonnement_wm2", "ensoleillement_min", "precipitation_mm"].includes(v) ? ["Météo", "#4fe08f"]
  : v.startsWith("evt_") ? ["Événements", "#ff9640"] : v === "region" ? ["Région", "#ffd166"] : ["Calendrier", "#7fb8ff"];
let shapM = null, shapA = "regional";
function grShap() {
  const dispo = D.shap || {};
  const ids = D.modeles.map(m => m.id);
  if (!shapM || !(dispo[shapM] && dispo[shapM][shapA])) shapM = ids.find(i => dispo[i] && dispo[i][shapA]) || ids[0];
  const choixM = `<div class="seg mini" role="radiogroup" aria-label="Modèle">${D.modeles.map((m, i) => { const ok = dispo[m.id] && Object.keys(dispo[m.id]).length; return `<input type="radio" name="shap-m" id="shap-${m.id}" value="${m.id}" ${m.id === shapM ? "checked" : ""} ${ok ? "" : "disabled"}><label for="shap-${m.id}" ${ok ? "" : 'style="opacity:.35;cursor:not-allowed"'}><span class="pastille" style="background:${COUL_M[i]}"></span>${esc(m.nom)}</label>`; }).join("")}</div>`;
  const choixA = `<div class="seg mini" role="radiogroup" aria-label="Architecture"><input type="radio" name="shap-a" id="shap-reg" value="regional" ${shapA === "regional" ? "checked" : ""}><label for="shap-reg">Régional</label><input type="radio" name="shap-a" id="shap-nat" value="national" ${shapA === "national" ? "checked" : ""}><label for="shap-nat">National</label></div>`;
  const d = dispo[shapM] && dispo[shapM][shapA];
  $("s-shap").textContent = "Part de chaque variable dans les prévisions 2022-2024 (moyenne des |valeurs SHAP|) · ↑ fait monter la conso prévue quand la variable augmente, ↓ la fait baisser";
  let corps = "";
  if (!d) corps = `<p class="cle">SHAP n'est pas disponible pour LightGBM : ses arbres linéaires ne le permettent pas. Choisir XGBoost ou CatBoost.</p>`;
  else {
    const tot = Object.values(d.mw).reduce((x, y) => x + y, 0) || 1;
    const lignes = Object.entries(d.mw).map(([v, mw]) => ({v, mw, part: mw / tot * 100, sens: d.sens ? d.sens[v] : null})).sort((x, y) => y.mw - x.mw);
    const max = lignes[0].part;
    const fam = {};
    lignes.forEach(l => { const [f] = FAMILLE(l.v); fam[f] = (fam[f] || 0) + l.part; });
    corps = `<div class="cle" style="margin-bottom:8px">${Object.entries(fam).sort((x, y) => y[1] - x[1]).map(([f, p]) => `<span><span class="pastille" style="background:${FAMILLE(f === "Passé de la conso" ? "lag_" : f === "Météo" ? "temperature_c" : f === "Événements" ? "evt_" : f === "Région" ? "region" : "heure")[1]}"></span> ${esc(f)} ${f0(p)} %</span>`).join("")}</div>` +
      lignes.map(l => { const [, c] = FAMILLE(l.v); const fl = l.sens == null || Math.abs(l.sens) < 0.2 ? "" : l.sens > 0 ? "↑" : "↓"; return `<div class="rang shap"><span>${esc(NOMS_VAR[l.v] || l.v)} <span class="sens">${fl}</span></span><span><div class="b" data-w="${l.part / max * 100}" style="width:0;background:${c};color:${c}"></div></span><span class="x num">${f1(l.part)} %</span></div>`; }).join("");
  }
  $("b-shap").innerHTML = choixM + choixA + corps;
  $("b-shap").querySelectorAll("input[name=shap-m]").forEach(e => e.addEventListener("change", () => { shapM = e.value; grShap(); }));
  $("b-shap").querySelectorAll("input[name=shap-a]").forEach(e => e.addEventListener("change", () => { shapA = e.value; grShap(); }));
  requestAnimationFrame(() => $("b-shap").querySelectorAll("[data-w]").forEach(e => { e.style.width = e.dataset.w + "%"; }));
}
function majGraphes() { grSerie(); grHeure(); grModeles(); grDuel(); grClassement(); grGrille(); grShap(); }

// ------------------------------------------------------------------ réglages
const j = (a, m, d) => Math.round((new Date(a, m, d) - jour0) / 864e5);
let PRESETS;
function construireReglages() {
  PRESETS = [
    {id: "tout", nom: "2022 à 2024", d: [0, ND - 1]},
    {id: "a2022", nom: "Année 2022", d: [j(2022, 0, 1), j(2022, 11, 31)]},
    {id: "a2023", nom: "Année 2023", d: [j(2023, 0, 1), j(2023, 11, 31)]},
    {id: "a2024", nom: "Année 2024", d: [j(2024, 0, 1), j(2024, 11, 31)]},
    {id: "hiver", nom: "Hiver 2022-2023", d: [j(2022, 11, 1), j(2023, 1, 28)]},
    {id: "ete", nom: "Été 2022", d: [j(2022, 5, 1), j(2022, 7, 31)]},
    {id: "froid", nom: "Vague de froid, déc. 2022", d: [j(2022, 11, 8), j(2022, 11, 18)]},
    {id: "chaud", nom: "Canicule, août 2023", d: [j(2023, 7, 17), j(2023, 7, 25)]},
  ];
  $("seg-modele").innerHTML = D.modeles.map((m, i) => `<input type="radio" name="modele" id="modele-${m.id}" value="${i}" ${i === 0 ? "checked" : ""}><label for="modele-${m.id}"><span class="pastille" style="background:${COUL_M[i]}"></span>${esc(m.nom)}</label>`).join("");
  $("preset").innerHTML = PRESETS.map(p => `<option value="${p.id}">${esc(p.nom)}</option>`).join("") + `<option value="" hidden>Période choisie</option>`;
  const d0 = $("d0"), d1 = $("d1");
  [d0, d1].forEach(e => { e.min = iso(0); e.max = iso(ND - 1); });
  d0.value = iso(0); d1.value = iso(ND - 1);
  document.querySelectorAll("input[name=modele]").forEach(e => e.addEventListener("change", () => { S.m = +e.value; toutMaj(false); }));
  document.querySelectorAll("input[name=mode]").forEach(e => e.addEventListener("change", () => { S.mode = e.value; toutMaj(false); }));
  document.querySelectorAll("input[name=jours]").forEach(e => e.addEventListener("change", () => { S.jours = e.value; toutMaj(true); }));
  $("preset").addEventListener("change", e => { const p = PRESETS.find(x => x.id === e.target.value); if (p) poserPeriode(p.d[0], p.d[1], p.id); });
  const dates = () => { let a = jourDe(d0.value), b = jourDe(d1.value); if (!Number.isFinite(a) || !Number.isFinite(b)) return; a = Math.max(0, Math.min(ND - 1, a)); b = Math.max(a, Math.min(ND - 1, b)); poserPeriode(a, b, ""); };
  d0.addEventListener("change", dates); d1.addEventListener("change", dates);
  $("retour").addEventListener("click", () => choisir(-1));
  addEventListener("keydown", e => { if (e.key === "Escape" && S.zone >= 0) choisir(-1); });
  const filtres = (ouvrir) => { $("reglages").hidden = !ouvrir; $("ouvrir-filtres").setAttribute("aria-expanded", String(ouvrir)); };
  $("ouvrir-filtres").addEventListener("click", ev => { ev.stopPropagation(); filtres($("reglages").hidden); });
  document.addEventListener("click", ev => { if (!$("reglages").hidden && !$("reglages").contains(ev.target)) filtres(false); });
  addEventListener("keydown", e => { if (e.key === "Escape") filtres(false); });
  $("replier").addEventListener("click", () => {
    const r = document.body.classList.toggle("replie");
    $("replier").textContent = r ? "Analyses" : "Fermer";
    if (!r) majGraphes();
    $("replier").setAttribute("aria-expanded", String(!r));
    setTimeout(placerAnime, 560);
  });
  // journée type : curseur et lecture
  const curseur = $("heure");
  curseur.addEventListener("input", () => { arreter(); poserHeure(+curseur.value); });
  $("lecture").addEventListener("click", () => lecture ? arreter() : jouer());
}
function placerAnime() { placer(); }
function poserPeriode(a, b, preset) {
  S.d0 = a; S.d1 = b;
  $("preset").value = preset;
  $("d0").value = iso(a); $("d1").value = iso(b);
  toutMaj(true);
}
function poserHeure(h) {
  S.heure = h;
  $("heure").value = h;
  $("heure-lab").textContent = h < 0 ? "Toute la journée" : `Journée type · ${String(h).padStart(2, "0")} h`;
  colorer(); majZone();
  if (!document.body.classList.contains("replie")) { grClassement(); grHeure(); }
}
let lecture = null;
function jouer() {
  $("lecture").textContent = "❚❚"; $("lecture").setAttribute("aria-label", "Arrêter l'animation");
  let h = S.heure < 0 ? 0 : (S.heure + 1) % 24;
  poserHeure(h);
  lecture = setInterval(() => { h = (h + 1) % 24; poserHeure(h); }, REDUIT ? 1500 : 900);
}
function arreter() {
  if (lecture) clearInterval(lecture);
  lecture = null;
  $("lecture").textContent = "▶"; $("lecture").setAttribute("aria-label", "Animer la journée type");
}
function toutMaj(recalcul) {
  if (recalcul) calculer();
  colorer(); majZone(); resumeFiltres(); grFrise();
  if (!document.body.classList.contains("replie")) majGraphes();
}
function resumeFiltres() {
  const p = PRESETS.find(x => x.d[0] === S.d0 && x.d[1] === S.d1);
  const per = p ? p.nom : `${fDate(S.d0)} → ${fDate(S.d1)}`;
  const jr = {tous: "", ouvres: " · ouvrés", repos: " · repos"}[S.jours];
  $("filtres-resume").textContent = `${D.modeles[S.m].nom} · ${per}${jr}`;
}

// ------------------------------------------------------------------ démarrage
async function demarrer() {
  try { await charger(); }
  catch (e) {
    $("charge-txt").textContent = location.protocol === "file:"
      ? "Ouvrir la page par un serveur : python3 -m http.server 8080 -d dashboard/public, puis http://localhost:8080"
      : "Impossible de lire les données (" + e.message + ").";
    return;
  }
  construireReglages();
  calculer();
  construireCarte();
  construireGraphes();
  majZone(); resumeFiltres(); grFrise();
  new ResizeObserver(() => grFrise()).observe($("b-frise"));
  if (D.rapide) $("zone-sous").title = "Résultats d'un essai rapide : à remplacer par le calcul complet";
  const c = $("chargement"); c.style.opacity = 0; setTimeout(() => c.remove(), 650);
}
demarrer();
}
