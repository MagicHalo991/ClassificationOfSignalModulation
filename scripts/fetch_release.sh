#!/usr/bin/env bash
# Скачивание весов и данных из GitHub Release и раскладка по папкам проекта.
# Запуск из корня проекта:  bash scripts/fetch_release.sh [тег]   (по умолчанию v1.0)
#
# После него приложение работает без датасета, обучения и пересчёта кэша:
#   checkpoints/*.pt                    веса моделей
#   results/evaluation/test/probs/      вкладка «Итоги исследования»
#   data/cache/iq_raw.npy               режим «тестовая часть RadioML»
# Скачивает через gh (если установлен и выполнен gh auth login — работает и для закрытого
# репозитория), иначе через curl (только для публичного).
set -euo pipefail

TAG="${1:-v1.0}"
REPO="MagicHalo991/ClassificationOfSignalModulation"

cd "$(dirname "$0")/.."
TMP=data/release_download
mkdir -p "$TMP"

if command -v gh >/dev/null 2>&1; then
    gh release download "$TAG" --repo "$REPO" --dir "$TMP" --clobber
else
    URL="https://github.com/$REPO/releases/download/$TAG"
    curl -fL --retry 3 -o "$TMP/SHA256SUMS.txt" "$URL/SHA256SUMS.txt"
    for f in $(awk '$2 != "iq_raw.npy" {print $2}' "$TMP/SHA256SUMS.txt"); do
        echo "скачивание $f"
        curl -fL --retry 3 -C - -o "$TMP/$f" "$URL/$f"
    done
fi

echo "проверка контрольных сумм"
( cd "$TMP" && grep -v ' iq_raw.npy$' SHA256SUMS.txt | sha256sum -c - )

echo "распаковка"
tar -xf "$TMP/checkpoints.tar"
tar -xf "$TMP/probs.tar"
mkdir -p data/cache
cat "$TMP"/iq_raw.part*.bin > data/cache/iq_raw.npy
grep ' iq_raw.npy$' "$TMP/SHA256SUMS.txt" | sed 's| iq_raw.npy$| data/cache/iq_raw.npy|' | sha256sum -c -

rm -rf "$TMP"
echo "Готово: python main.py"
