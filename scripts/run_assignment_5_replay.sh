#!/usr/bin/env bash
# Run in the repository root, in a fresh outputs/ tree. Prerequisites in docs/methods/17*.
set -euo pipefail
for d in guard-final guard-vil guard-throughput guard-terrain guard-orfd-control; do
    if [[ -e "outputs/$d" ]]; then echo "Use a fresh output directory: outputs/$d" >&2; exit 1; fi
done
mkdir -p outputs
run_eval_h5() {
    local group="$1" dest="$2"
    shift 2
    local ids=() common="data/processed/$group"
    for sid in "$@"; do ids+=(--sample-id "$sid"); done
    if (( ! ${#ids[@]} )); then ids=(--all); fi
    local terrain=()
    if [[ "$group" == orfd ]]; then terrain=(--unstructured); fi
    echo "Starting $group"
    python scripts/run_pipeline.py --parallel --overlay --lane-cuda-graph --decoder nvdec --detection-config checkpoints/experiment/fp16/detector.yaml --twin large --pace-fps 30 --road-guard "${terrain[@]}" --common "$common/common.yaml" "${ids[@]}" --max-frames 240 --output "$dest" --no-video > "outputs/release-$group.log"
    if [[ "${ids[0]}" == --all ]]; then ids=(); fi
    python scripts/check_perception.py --manifest "$common/manifest.yaml" --output "$dest" "${ids[@]}" > "$dest/audit-$group.json"
}
run_eval_h5 cn-extra30 outputs/guard-final urban coach passing cross
run_eval_h5 cn-roads outputs/guard-final jq249 jq264 jq267 jq309 dj12304 dj13708 dj14948 dj16722
python scripts/summarize_realtime.py outputs/guard-final --by-source
python scripts/run_pipeline.py --parallel --overlay --lane-cuda-graph --decoder nvdec --detection-config checkpoints/experiment/fp16/detector.yaml --twin large --road-guard --profile --no-video --sample-id urban --common data/processed/cn-extra30/common.yaml --max-frames 240 --output outputs/guard-throughput > outputs/release-throughput.log
run_eval_h5 orfd outputs/guard-terrain
run_eval_h5 vil-causal outputs/guard-vil
python scripts/evaluate_vil_replay.py outputs/guard-vil  > outputs/guard-vil/vil.json
for ds in cn-extra30 cn-roads orfd; do
 case "$ds" in
  cn-extra30) out=guard-final; ids="urban coach passing cross";;
  cn-roads) out=guard-final; ids="jq249 jq264 jq267 jq309 dj12304 dj13708 dj14948 dj16722";;
  orfd) out=guard-terrain; ids="orfd1 orfd2 orfd3";;
 esac
 selection=()
 for sid in $ids; do selection+=(--sample-id "$sid"); done
 python scripts/run_pipeline.py --common "data/processed/$ds/common.yaml" "${selection[@]}" --render-only --output outputs/$out
done
python scripts/run_pipeline.py --common data/processed/orfd/common.yaml --all --twin large --road-guard \
    --parallel --lane-cuda-graph --decoder nvdec --detection-config checkpoints/experiment/fp16/detector.yaml \
    --no-video --output outputs/guard-orfd-control
python scripts/check_perception.py --manifest data/processed/orfd/manifest.yaml \
    --output outputs/guard-orfd-control > outputs/guard-orfd-control/audit.json
python scripts/render_assignment_5_reels.py outputs/guard-final
python scripts/render_assignment_5_reels.py outputs/guard-terrain --terrain
python - <<'PY'
from pathlib import Path
import json
from scripts.summarize_realtime import aggregate
root = Path("outputs/guard-final")
groups = sorted([[p.parent] for p in root.glob("*/summary.json")])
(root/"timing.json").write_text(json.dumps(aggregate(groups), indent=2))
PY
