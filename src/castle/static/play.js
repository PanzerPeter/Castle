import {Chessground} from "https://esm.sh/chessground@9.2.1";
import {Chess} from "https://esm.sh/chess.js@1.4.0";
const $ = id => document.getElementById(id);
const game = new Chess(); let human = 'w', orient = 'w', busy = false, lastMove;
const color = c => c === 'w' ? 'white' : 'black';
const cg = Chessground($('cg'), {movable: {free: false, showDests: true, events: {after: onUser}},
  premovable: {enabled: false}, highlight: {lastMove: true, check: true}, animation: {duration: 180}});
new ResizeObserver(() => cg.redrawAll()).observe($('board'));
function dests(){
  const m = new Map();
  if (busy || game.isGameOver() || game.turn() !== human) return m;
  for (const mv of game.moves({verbose: true})) m.set(mv.from, [...(m.get(mv.from) || []), mv.to]);
  return m;
}
function sync(){
  cg.set({fen: game.fen(), turnColor: color(game.turn()), check: game.inCheck(), lastMove,
          movable: {color: color(human), dests: dests()}});
  const h = game.history(); let html = '';
  for (let i = 0; i < h.length; i += 2)
    html += `<span class="n">${i/2+1}.</span><span${i===h.length-1?' class="cur"':''}>${h[i]}</span>`
          + `<span${i+1===h.length-1?' class="cur"':''}>${h[i+1]||''}</span>`;
  $('moves').innerHTML = html; $('moves').scrollTop = 1e9;
  const over = game.isGameOver();
  const res = game.isCheckmate() ? (game.turn() === human ? 'Checkmate. Engine wins.' : 'Checkmate. You win!')
    : game.isStalemate() ? 'Stalemate.' : game.isThreefoldRepetition() ? 'Draw by repetition.'
    : game.isInsufficientMaterial() ? 'Draw, insufficient material.' : game.isDraw() ? 'Draw.' : '';
  const st = res || (busy ? 'Engine thinking...' : game.turn() === human ? 'Your move.' : 'Engine to move.');
  $('statusText').textContent = st; $('statusCard').classList.toggle('over', over);
  $('banner').textContent = res; $('banner').style.display = over ? 'block' : 'none';
  $('engTag').classList.toggle('busy', busy);
  $('engTag').style.order = orient === human ? 0 : 2; $('youTag').style.order = orient === human ? 2 : 0;
  const engineTurn = !over && game.turn() !== human;
  $('engTag').classList.toggle('turn', engineTurn); $('youTag').classList.toggle('turn', !over && !engineTurn);
  $('undoBtn').disabled = busy; $('goBtn').disabled = busy || over;
  $('wBtn').classList.toggle('on', human === 'w'); $('bBtn').classList.toggle('on', human === 'b');
}
function onUser(from, to){
  const p = game.get(from);
  if (p && p.type === 'p' && (to[1] === '8' || to[1] === '1')) return askPromo(from, to);
  play(from, to);
}
function askPromo(from, to){
  const box = $('promoPieces'); box.innerHTML = '';
  for (const r of ['queen', 'rook', 'bishop', 'knight']){
    const el = document.createElement('piece'); el.className = `${color(human)} ${r}`;
    el.onclick = () => { $('promo').style.display = 'none'; play(from, to, r === 'knight' ? 'n' : r[0]); };
    box.appendChild(el);
  }
  $('promo').style.display = 'flex';
}
function play(from, to, promotion){
  try { game.move({from, to, promotion}); } catch { sync(); return; }
  lastMove = [from, to]; sync(); setTimeout(engineMove, 30);
}
async function engineMove(){
  if (busy || game.isGameOver()) return; busy = true; sync();
  let j;
  try {
    const r = await fetch('/api/move', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({moves: game.history({verbose: true}).map(m => m.lan), playouts: +$('playouts').value})});
    j = await r.json();
  } catch (e) { j = {error: 'server unreachable'}; }
  busy = false;
  if (j.error){ sync(); $('statusText').textContent = j.error; return; }
  const u = j.move, m = game.move({from: u.slice(0,2), to: u.slice(2,4), promotion: u[4]}); lastMove = [m.from, m.to];
  const w = j.wdl_white; ['w','d','l'].forEach((k, i) => $(k).style.width = (100 * w[i]) + '%');
  $('evalfill').style.height = (100 * (w[0] + w[1] / 2)) + '%';
  $('cp').textContent = (j.cp_white > 0 ? '+' : '') + (j.cp_white / 100).toFixed(2);
  $('nodes').textContent = j.nodes.toLocaleString(); $('pv').textContent = j.pv;
  sync();
}
function newGame(side){
  if (busy) return; human = orient = side; game.reset(); lastMove = undefined;
  cg.set({orientation: color(side)}); $('evalbar').classList.toggle('flip', side === 'b');
  $('evalfill').style.height = '50%'; ['cp','nodes','pv'].forEach(k => $(k).textContent = '-');
  sync(); if (side === 'b') setTimeout(engineMove, 30);
}
function undo(){
  if (busy) return; game.undo(); if (game.turn() !== human) game.undo();
  const h = game.history({verbose: true}); lastMove = h.length ? [h.at(-1).from, h.at(-1).to] : undefined; sync();
}
function flip(){
  orient = orient === 'w' ? 'b' : 'w'; cg.toggleOrientation(); $('evalbar').classList.toggle('flip'); sync();
}
$('playouts').oninput = e => $('plyVal').textContent = e.target.value;
Object.assign(window, {newGame, undo, flip, engineMove});
sync();
