#!/bin/bash
# Doble clic en Finder: arranca el detector sin ventana de OpenCV y abre la página.
# Para pararlo: botón "Detener" en la página, o cierra esta ventana de Terminal.
cd "$(dirname "$0")" || exit 1
URL="http://localhost:8000/"
if [ ! -x .venv/bin/python ]; then
  echo "No encuentro .venv en $(pwd). Crea el entorno antes (ver README)."
  read -r -p "Pulsa Enter para cerrar." _
  exit 1
fi
.venv/bin/python detector_ane.py &
PID=$!
trap 'kill $PID 2>/dev/null' EXIT HUP INT TERM
echo "Cargando modelos y cámara…"
for _ in $(seq 1 120); do
  if curl -s -o /dev/null "$URL"; then open "$URL"; break; fi
  kill -0 $PID 2>/dev/null || break
  sleep 1
done
wait $PID
echo "Detector cerrado. Puedes cerrar esta ventana."
