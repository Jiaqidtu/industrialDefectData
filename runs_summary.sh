#!/bin/bash
# runs/ 下所有实验的一览。纯文本处理，可在登录节点跑。
#
#   ./runs_summary.sh                 全部，按 val mAP50 降序
#   ./runs_summary.sh 'f_'            只看名字含 f_ 的
#   ./runs_summary.sh '' name         按名字排序
#   ./runs_summary.sh 'md10' test     按 test mAP50 排序
#
# 列：run / 数据 / 标注比例 / 分辨率 / 轮数 / 蒸馏 / 完成 / 可训练M / val / test
cd "$(dirname "$0")"
FILTER="${1:-}"
SORT="${2:-val}"

{
for f in runs/*/results.json; do
    n=$(basename "$(dirname "$f")")
    [ -n "$FILTER" ] && case "$n" in *"$FILTER"*) ;; *) continue ;; esac
    jq -r --arg n "$n" '
      [ $n,
        (.args.data // "?" | sub("-3way";"") | sub("neu-det";"neu") | sub("neu-gc10";"merge")),
        (.args.train_frac // 1 | tostring),
        (.args.imgsz // 0 | tostring),
        (.args.epochs // 0 | tostring),
        (.args.distill // "-"),
        (if .complete then "ok" else "半" end),
        (.params.trainable_M // 0 | tostring),
        (.best.mAP50 // 0 | .*10000 | round / 10000 | tostring)
      ] | @tsv' "$f" 2>/dev/null
done
} | while IFS=$'\t' read -r n data frac sz ep dist done_ tr val; do
    # 找该 run 的 test 结果（几种命名都试）
    t="--"
    for c in "runs/${n}_test.json" "runs/${n}_test_neu.json" "runs/${n}/test.json" \
             "runs/${n}/test_ultra.json" "runs/${n}/test_rtdetr.json"; do
        [ -f "$c" ] && { t=$(jq -r '.mAP50 // "--" | if type=="number" then .*10000|round/10000 else . end' "$c"); break; }
    done
    printf "%-16s %-6s %-5s %-5s %-5s %-6s %-4s %-7s %-7s %s\n" \
        "$n" "$data" "$frac" "$sz" "$ep" "$dist" "$done_" "$tr" "$val" "$t"
done | {
    case "$SORT" in
        name) sort ;;
        test) sort -k10 -rn ;;
        *)    sort -k9  -rn ;;
    esac
} | awk 'BEGIN{printf "%-16s %-6s %-5s %-5s %-5s %-6s %-4s %-7s %-7s %s\n","run","数据","frac","imgsz","轮","蒸馏","完成","可训M","val","test"; print "----------------------------------------------------------------------------------------"} {print}'
