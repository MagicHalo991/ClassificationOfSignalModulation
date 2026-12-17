#!/usr/bin/env bash
# Упаковка файлов, которых нет в git, для GitHub Release.
# Запуск из корня проекта:  bash scripts/make_release.sh [папка]   (по умолчанию ../release)
#
# Что попадает в релиз:
#   checkpoints.tar          веса всех моделей (checkpoints/*.pt)
#   probs.tar                вероятности на test для вкладки «Итоги» (results/evaluation/test/probs)
#   iq_raw.npy.part-aa, -ab  сигналы для режима «тестовая часть» (data/cache/iq_raw.npy, разрезан:
#                            у GitHub Release ограничение 2 ГБ на файл)
#   SHA256SUMS               контрольные суммы архивов и итогового iq_raw.npy
# Скачать и разложить на другой машине: bash scripts/fetch_release.sh
set -euo pipefail

OUT="${1:-../release}"
PART_SIZE=1900M

cd "$(dirname "$0")/.."
for f in checkpoints data/cache/iq_raw.npy results/evaluation/test/probs/labels.npy; do
    [ -e "$f" ] || { echo "нет $f"; exit 1; }
done
mkdir -p "$OUT"
rm -f "$OUT"/checkpoints.tar "$OUT"/probs.tar "$OUT"/iq_raw.npy.part-* "$OUT"/SHA256SUMS

echo "веса -> $OUT/checkpoints.tar"
tar -cf "$OUT/checkpoints.tar" checkpoints/*.pt

echo "вероятности -> $OUT/probs.tar"
tar -cf "$OUT/probs.tar" results/evaluation/test/probs

echo "iq_raw.npy -> $OUT/iq_raw.npy.part-*"
split -b "$PART_SIZE" data/cache/iq_raw.npy "$OUT/iq_raw.npy.part-"

echo "контрольные суммы"
IQ_SUM=$(sha256sum data/cache/iq_raw.npy | cut -d' ' -f1)
( cd "$OUT" && sha256sum checkpoints.tar probs.tar iq_raw.npy.part-* > SHA256SUMS \
    && echo "$IQ_SUM  iq_raw.npy" >> SHA256SUMS )

ls -lh "$OUT"
cat <<EOF

Готово. Загрузить в релиз (после git push):
  gh release create v1.0 $OUT/* --title "Веса и данные v1.0" --notes "Файлы для запуска приложения без обучения"
или вручную: GitHub -> Releases -> Draft a new release, тег v1.0, перетащить все файлы из $OUT.
EOF
