# Windows の配布物に入れる OpenVINO (HuBERT などを Intel の NPU で、歌声の分離を NPU か CPU で動かすときのランタイム)。common.sh の後に source して使う。
#   fetch_openvino         PyPI の wheel を $OUT/build-openvino に取得する (版は固定。大きさと SHA-256 を照合する)
#   add_openvino <置き場>  wheel から、要る DLL とライセンスの文書だけを <置き場>/openvino に入れる
# 単体で試すとき:
#   bash -c 'source tools/package/common.sh; source tools/package/openvino.sh; fetch_openvino; add_openvino <空のフォルダ>'
# 要るもの: curl、sha256sum、python3 (wheel = zip の展開)
# 環境変数: VCCLIENT_OPENVINO_WHEEL=<取得してある wheel> (接続せずに作るとき。照合は同じ)
#
# DLL は変更しない。CPU のプラグインは、歌声の分離を CPU で動かすのに使う。GPU / AUTO などのプラグインと、IR 以外のモデルの読み込み (ONNX など) は使わないので入れない。
# wheel に無くて、利用者の PC に要るもの:
#   msvcp140.dll、vcruntime140.dll、vcruntime140_1.dll  Visual C++ 2015-2022 再頒布可能パッケージ (x64) の 14.42 以降
#   ze_loader.dll                                       Intel の NPU (か GPU) のドライバに入っている
OPENVINO_VERSION=2026.5.1
OPENVINO_URL=https://files.pythonhosted.org/packages/c1/02/ffe17492fab61ad4de51874a8821ec4eda88113547c6467b8229eba28105/openvino-2026.5.1-23908-cp311-cp311-win_amd64.whl
OPENVINO_SIZE=87595689
OPENVINO_SHA256=f5a3de8eca410d150e807a40118e67331b0053e133a375dfce87dc8b7aa914fb
# 版を変えるときは、下の 2 つの一覧も wheel の中身と見比べる (DLL の依存と、licenses/ に増えた文書)
OPENVINO_DLLS=(
  openvino.dll openvino_c.dll openvino_ir_frontend.dll
  openvino_intel_npu_plugin.dll openvino_intel_npu_compiler.dll openvino_intel_npu_compiler_loader.dll
  openvino_intel_npu_vm_runtime.dll openvino_intel_cpu_plugin.dll tbb12.dll
)
OPENVINO_NOTICES=(
  runtime-third-party-programs.txt onednn_third-party-programs.txt onetbb_third-party-programs.txt
)

# 大きさと SHA-256 が、決めてあるものと同じこと
check_openvino() {
  local size sha
  size=$(wc -c < "$1" | tr -d ' ')
  if [ "$size" != "$OPENVINO_SIZE" ]; then
    echo "$1: the size is $size, expected $OPENVINO_SIZE" >&2
    return 1
  fi
  sha=$(sha256sum < "$1" | cut -d' ' -f1)
  if [ "$sha" != "$OPENVINO_SHA256" ]; then
    echo "$1: the SHA-256 is $sha, expected $OPENVINO_SHA256" >&2
    return 1
  fi
}

fetch_openvino() {
  if [ -n "${VCCLIENT_OPENVINO_WHEEL:-}" ]; then
    OPENVINO_WHEEL=$VCCLIENT_OPENVINO_WHEEL
    check_openvino "$OPENVINO_WHEEL"
    return
  fi
  OPENVINO_WHEEL=$OUT/build-openvino/${OPENVINO_URL##*/}
  # 前に取得したものが使えれば、それを使う
  if [ -f "$OPENVINO_WHEEL" ] && check_openvino "$OPENVINO_WHEEL"; then return; fi
  mkdir -p "$OUT/build-openvino"
  curl -fsSL --retry 5 --retry-delay 5 --retry-all-errors --connect-timeout 30 --speed-limit 10000 --speed-time 60 \
    -o "$OPENVINO_WHEEL.part" "$OPENVINO_URL"
  check_openvino "$OPENVINO_WHEEL.part"
  mv "$OPENVINO_WHEEL.part" "$OPENVINO_WHEEL"
}

add_openvino() {
  local info=openvino-$OPENVINO_VERSION.dist-info/licenses f
  local files=()
  for f in "${OPENVINO_DLLS[@]}"; do files+=("openvino/libs/$f" "$f"); done
  files+=("$info/LICENSE" licenses/LICENSE.txt)
  for f in "${OPENVINO_NOTICES[@]}"; do files+=("$info/licensing/$f" "licenses/$f"); done
  mkdir -p "$1/openvino/licenses"
  # 名前を指定したものだけを取り出す (wheel の中の名前と、置く名前の組)。1 つでも無ければ、何も書かずに失敗する
  python3 -I - "$OPENVINO_WHEEL" "$1/openvino" "${files[@]}" <<'PY'
import os
import shutil
import sys
import zipfile

wheel, out, *files = sys.argv[1:]
pairs = list(zip(files[::2], files[1::2]))
with zipfile.ZipFile(wheel) as z:
    missing = [member for member, _ in pairs if member not in z.namelist()]
    if missing:
        sys.exit("not found in the OpenVINO wheel: " + ", ".join(missing))
    for member, name in pairs:
        with z.open(member) as src, open(os.path.join(out, name), "wb") as dst:
            shutil.copyfileobj(src, dst)
PY
}
