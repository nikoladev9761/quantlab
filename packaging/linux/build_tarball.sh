#!/usr/bin/env bash
set -euo pipefail

VERSION="${1:-0.1.0}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIST_DIR="${ROOT_DIR}/dist"
STAGE_DIR="${DIST_DIR}/quantlab-client-${VERSION}-linux-x86_64"

rm -rf "${STAGE_DIR}"
mkdir -p "${STAGE_DIR}/bin" "${STAGE_DIR}/share/applications"

if [[ -d "${DIST_DIR}/quantlab-client" ]]; then
  cp -a "${DIST_DIR}/quantlab-client/." "${STAGE_DIR}/bin/"
fi

cp -f "${ROOT_DIR}/LICENSE" "${STAGE_DIR}/LICENSE"
cp -f "${ROOT_DIR}/NOTICE" "${STAGE_DIR}/NOTICE"

cat > "${STAGE_DIR}/share/applications/quantlab.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=QuantLab
Comment=QuantLab v2.5 Modular Zero-Waste LLM Optimizer
Exec=quantlab-client
Terminal=false
Categories=Development;Science;
EOF

tar -C "${DIST_DIR}" -czf "${DIST_DIR}/quantlab-client-${VERSION}-linux-x86_64.tar.gz" "quantlab-client-${VERSION}-linux-x86_64"
echo "Built ${DIST_DIR}/quantlab-client-${VERSION}-linux-x86_64.tar.gz"
