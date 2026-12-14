namespace EdgeBrain.Features.Live;

internal static class LivePage
{
    public const string Html = """
<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>edge-ai · figura en vivo</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 24px; background: #fafafa; color: #222; }
  h1 { font-size: 20px; margin: 0 0 6px; }
  .intro { max-width: 760px; color: #444; line-height: 1.4; margin-bottom: 18px; }
  .flow { font-family: ui-monospace, monospace; background: #eee; padding: 6px 10px; border-radius: 6px; display: inline-block; }
  .event { background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 12px; margin-bottom: 14px; }
  .row { display: flex; gap: 16px; align-items: flex-start; flex-wrap: wrap; }
  canvas { border: 1px solid #ccc; background: #fff; }
  pre { background: #f3f3f3; padding: 8px; white-space: pre-wrap; border-radius: 6px; font-size: 12px; max-width: 520px; }
  .meta { font-size: 13px; color: #555; margin-bottom: 8px; }
  .reply { font-size: 18px; margin: 6px 0; }
  .error { color: #a33; }
  .label { font-size: 12px; color: #777; margin: 0 0 4px; }
</style>
</head>
<body>
<h1>Figura en vivo</h1>
<div class="intro">
  Dibujas con el dedo índice frente a la cámara del Mac (MediaPipe). El Mac envía los puntos a este cerebro
  .NET en la PC, que decide la forma con reglas geométricas y pide a Gemma 4 E4B, corriendo en local con
  llama-server, una frase en español.
  <div style="margin-top:8px"><span class="flow">Mac (MediaPipe) → PC (.NET brain :5080) → Gemma 4 E4B (llama-server :8081)</span></div>
</div>
<div id="status" class="meta">Conectando…</div>
<div id="events"></div>
<script>
const eventsEl = document.getElementById('events');
const statusEl = document.getElementById('status');
const es = new EventSource('/api/live/events');
es.onopen = () => statusEl.textContent = 'En vivo';
es.onerror = () => statusEl.textContent = 'Desconectado; reintentando…';
es.onmessage = (m) => render(JSON.parse(m.data));

function fit(w, h, cw, ch) {
  const s = Math.min(cw / w, ch / h);
  return { s, ox: (cw - w * s) / 2, oy: (ch - h * s) / 2 };
}

function canvasFor(label) {
  const wrap = document.createElement('div');
  const l = document.createElement('p');
  l.className = 'label';
  l.textContent = label;
  const c = document.createElement('canvas');
  c.width = 300; c.height = 300;
  wrap.append(l, c);
  return { wrap, canvas: c };
}

function drawStroke(canvas, e) {
  const g = canvas.getContext('2d');
  const f = fit(e.ancho, e.alto, canvas.width, canvas.height);
  g.strokeStyle = '#1a6fd1'; g.lineWidth = 2;
  g.beginPath();
  e.puntos.forEach((p, i) => {
    const x = f.ox + p[0] * f.s, y = f.oy + p[1] * f.s;
    i === 0 ? g.moveTo(x, y) : g.lineTo(x, y);
  });
  g.stroke();
}

function drawShape(canvas, e) {
  const g = canvas.getContext('2d');
  const f = fit(e.ancho, e.alto, canvas.width, canvas.height);
  const fig = e.figura;
  g.strokeStyle = '#1d8a3a'; g.fillStyle = '#1d8a3a'; g.lineWidth = 2;
  if (fig.figura === 'circulo' && fig.centro && fig.radio) {
    g.beginPath();
    g.arc(f.ox + fig.centro[0] * f.s, f.oy + fig.centro[1] * f.s, fig.radio * f.s, 0, Math.PI * 2);
    g.stroke();
  } else if (fig.vertices) {
    g.beginPath();
    fig.vertices.forEach((p, i) => {
      const x = f.ox + p[0] * f.s, y = f.oy + p[1] * f.s;
      i === 0 ? g.moveTo(x, y) : g.lineTo(x, y);
    });
    g.closePath(); g.stroke();
  } else if (fig.centro) {
    g.beginPath();
    g.arc(f.ox + fig.centro[0] * f.s, f.oy + fig.centro[1] * f.s, 4, 0, Math.PI * 2);
    g.fill();
  }
  g.fillStyle = '#222'; g.font = '14px system-ui';
  g.fillText(fig.figura, 8, 18);
}

function render(e) {
  const card = document.createElement('div');
  card.className = 'event';

  const meta = document.createElement('div');
  meta.className = 'meta';
  const t = new Date(e.at).toLocaleTimeString();
  meta.textContent = `${t} · ${e.puntosRecibidos} puntos · reglas ${e.rulesMs.toFixed(1)} ms · Gemma ${e.gemmaMs.toFixed(0)} ms · total ${e.totalMs.toFixed(0)} ms`;

  const row = document.createElement('div');
  row.className = 'row';
  const stroke = canvasFor('Trazo recibido del Mac');
  const shape = canvasFor('Forma decidida por las reglas');
  row.append(stroke.wrap, shape.wrap);
  drawStroke(stroke.canvas, e);
  drawShape(shape.canvas, e);

  const info = document.createElement('div');
  const reply = document.createElement('div');
  reply.className = 'reply';
  if (e.mensaje) { reply.textContent = e.mensaje; }
  else { reply.textContent = 'Sin frase de Gemma'; reply.classList.add('error'); }
  const err = document.createElement('div');
  err.className = 'meta';
  if (e.error) err.textContent = 'Motivo: ' + e.error;
  const promptLabel = document.createElement('p');
  promptLabel.className = 'label';
  promptLabel.textContent = 'Prompt enviado a Gemma';
  const prompt = document.createElement('pre');
  prompt.textContent = e.prompt;
  const replyLabel = document.createElement('p');
  replyLabel.className = 'label';
  replyLabel.textContent = 'Respuesta de Gemma';
  const raw = document.createElement('pre');
  raw.textContent = e.reply ?? '(sin respuesta)';
  info.append(reply, err, promptLabel, prompt, replyLabel, raw);

  card.append(meta, row, info);
  eventsEl.prepend(card);
  while (eventsEl.children.length > 20) eventsEl.lastChild.remove();
}
</script>
</body>
</html>
""";
}
