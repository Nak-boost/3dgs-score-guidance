#!/bin/sh
# 编译中英文两份报告；中间文件放在 outputs/report
cd "$(dirname "$0")" || exit 1
T=../outputs/report; mkdir -p "$T"
for f in 稀疏视角三维重建课程报告-*.tex; do
  n="${f%.tex}"
  (latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir="$T/$n" "$f" > "$T/$n.txt" 2>&1 \
    && cp "$T/$n/$n.pdf" . && echo "完成：$n.pdf" || { echo "失败：$n"; grep -A4 '^!' "$T/$n.txt"; }) &
done
wait
