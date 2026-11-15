#!/bin/bash

#---- 先下载前5个shard和val进行流程测试
# for i in 2 3 4 5; do
#     # 注意数字格式化，补零到 6 位
#     filename=$(printf "edu_fineweb_train_%06d.bin" $i)
#     echo "Downloading $filename ..."
#     wget -c "https://hf-mirror.com/datasets/karpathy/fineweb-edu-100B-gpt2-token-shards/resolve/main/$filename"
# done

# wget -c "https://hf-mirror.com/datasets/karpathy/fineweb-edu-100B-gpt2-token-shards/resolve/main/edu_fineweb_val_000000.bin"


#----- 下载剩余的shard，默认下载 6~1001，可指定范围
# 用法:
#   bash download_remaining.sh            # 下 6~1001
#   bash download_remaining.sh 6 100      # 下 6~100
set -u

START=${1:-6}
END=${2:-1001}

DIR=/root/autodl-tmp/GPT2/data/edu_fineweb100B
BASE=https://hf-mirror.com/datasets/karpathy/fineweb-edu-100B-gpt2-token-shards/resolve/main

mkdir -p "$DIR"
cd "$DIR" || exit 1

echo "=============================================="
echo "下载范围: train ${START} ~ ${END}"
echo "保存目录: $DIR"
echo "=============================================="

FAILED=0
SKIPPED=0
DONE=0

for i in $(seq "$START" "$END"); do
    f=$(printf "edu_fineweb_train_%06d.bin" "$i")

    # 已存在且 > 100MB → 跳过
    if [ -f "$f" ] && [ $(stat -c%s "$f") -gt 100000000 ]; then
        SKIPPED=$((SKIPPED+1))
        continue
    fi

    echo "[$(date +%H:%M:%S)] [down] $f"
    if wget -c -q --show-progress "$BASE/$f"; then
        DONE=$((DONE+1))
    else
        echo "⚠️  $f 下载失败，重跑可续传"
        FAILED=$((FAILED+1))
    fi
done

echo ""
echo "=============================================="
TOTAL=$(ls edu_fineweb_train_*.bin 2>/dev/null | wc -l)
echo "本次：新下载 $DONE，跳过 $SKIPPED，失败 $FAILED"
echo "当前 train shard 总数: $TOTAL / 1001"
[ "$FAILED" -gt 0 ] && echo "⚠️  有 $FAILED 个失败，重新运行本脚本会自动续传"
echo "=============================================="