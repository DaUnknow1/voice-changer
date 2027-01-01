VCClient
========

Real-time voice changer that uses AI.
AI を用いたリアルタイムのボイスチェンジャーです。

English follows the Japanese text.


起動のしかた
------------
  ウィンドウつき:
    Windows  vcclient-app.exe をダブルクリック
    macOS    VCClient.app をダブルクリック
    Linux    ./vcclient-app
  ウィンドウを閉じると、サーバも終わります。

  サーバだけ (ブラウザか API から使う):
    Windows  vcclient-server.exe
    macOS    VCClient.app/Contents/MacOS/vcclient-server --port 18888
    Linux    ./vcclient-server
  起動したら、ブラウザで http://127.0.0.1:18888/ を開きます。ポート 18888 が使われているときは、
  空いている次のポートを使います (実際の場所は起動時に表示されます)。--port で指定したときは、
  そのポートだけを使います。オプションの一覧は vcclient-server --help。

最初の起動
----------
ボイスモデルは入っていません。画面の「モデルをアップロード」で RVC v2 の .pth を入れるか、
「サンプルを取得」を使ってください。
変換に必要な共用モデル (HuBERT と AstraF0、あわせて約 190 MB) は、最初の起動のときに
Hugging Face と GitHub から取得してデータの置き場に保存します (--no-auto-download で止められます)。
データの置き場:
    Windows  %APPDATA%\vcclient
    macOS    ~/Library/Application Support/vcclient
    Linux    ~/.local/share/vcclient

GPU
---
「詳細設定」でバックエンドを選びます。CPU だけでも動きます。
    Windows  DirectML (Direct3D 12 対応の GPU。メーカーは問いません)
             Windows 10 では、付属の DirectML.dll が古いので、新しいものを自分で置く必要があります。
             https://www.nuget.org/packages/Microsoft.AI.DirectML で「Download package」を押し、
             取得した .nupkg の拡張子を .zip に変えて展開して、中の bin\x64-win\DirectML.dll を
             vcclient-server.exe と同じフォルダに置いてください。Windows 11 では要りません。
             GPU が複数あるときは、「詳細設定」の「GPU」で使うものを選べます。
             Intel Core Ultra の NPU も使えます (下の「NPU」)。
    macOS    Metal (Apple シリコン)
    Linux    TensorRT (NVIDIA の GPU)。NVIDIA のドライバに加えて、NVIDIA のライブラリ (TensorRT for RTX 1.7 と
             CUDA 12 のランタイム) が必要です。これらは NVIDIA の許諾の下で配布されているもので、
             この配布物には入っていません。次の手順で使えます。
               1. 「詳細設定」を開くと、バックエンドの欄に「GPU 用ライブラリ (NVIDIA)」が出ます。
               2. 表示される NVIDIA のライセンスを確かめてから、「取得する」を押します。NVIDIA の配布元 (PyPI)
                  から約 90 MB を取得し、データの置き場の runtime/tensorrt (約 210 MB) に保存します。
               3. 取得が終わると、バックエンドに tensorrt が選べるようになります (再起動は不要です)。
             OS に libtensorrt_rtx.so.1 と libcudart.so.12 が入っている場合は、取得しなくても使えます。
             NVIDIA のドライバが無い計算機では、取得しても TensorRT は使えません。
             取得したライブラリは「データ管理」の「GPU 用ライブラリ (NVIDIA)」で消せます。

NPU (Windows、実験的)
---------------------
Intel Core Ultra の NPU で、音声の分析 (HuBERT) を行えます。ボイスモデルは GPU で動きます。初期設定ではオフです。
「詳細設定」でバックエンドを DirectML にして、「音声の分析 (HuBERT)」を「NPU」にしてください。
初回の開始には、モデルを NPU 向けにコンパイルするので時間がかかります。
NPU のある実機では、まだ動作を確かめていません。
要るもの:
    - Windows 11 と、NPU のある Intel Core Ultra
    - 最新の Intel NPU ドライバ
      https://www.intel.com/content/www/us/en/download/794734/intel-npu-driver-windows.html
    - Visual C++ 2015-2022 再頒布可能パッケージ (x64) の 14.42 以降。多くの PC には、もう入っています。
      https://aka.ms/vs/17/release/vc_redist.x64.exe
openvino フォルダは、このためのもの (OpenVINO、Apache License 2.0) です。NPU を使わないなら、消してもかまいません。

動作条件
--------
    Windows  Windows 10/11 (x64、AVX2)。ウィンドウには WebView2 ランタイム (Windows 11 には付属)
    macOS    Apple シリコン、macOS 14 以降
    Linux    x86-64 (AVX2)、glibc 2.39 以降、ALSA (libasound2)。ウィンドウには WebKitGTK 4.1
             (Ubuntu: libwebkit2gtk-4.1-0)

このアプリにはコード署名がありません。
    Windows  SmartScreen が警告を出すことがあります: 「詳細情報」→「実行」。
    macOS    初回は VCClient.app を右クリック →「開く」。それでも開けないときは:
             xattr -dr com.apple.quarantine VCClient.app

ライセンス
----------
LICENSE.txt (このアプリ、MIT) と THIRD-PARTY-LICENSES.txt。同じ内容は画面の「ライセンス情報」
にも出ます。ボイスモデルには、それぞれの利用規約があります。


Start
-----
  With a window:
    Windows  double-click vcclient-app.exe
    macOS    double-click VCClient.app
    Linux    ./vcclient-app
  Closing the window stops the server.

  Server only (use it from a browser or through the API):
    Windows  vcclient-server.exe
    macOS    VCClient.app/Contents/MacOS/vcclient-server --port 18888
    Linux    ./vcclient-server
  Then open http://127.0.0.1:18888/ in a browser. If port 18888 is in use, the
  server takes the next free port; the address is printed when it starts. A port
  given with --port is used as it is. All options: vcclient-server --help.

First start
-----------
No voice model is included. Upload an RVC v2 .pth file ("Upload model") or use
"Get samples".
The shared models needed for conversion (HuBERT and AstraF0, about 190 MB in
total) are downloaded from Hugging Face and GitHub on the first start and kept in the data
folder (--no-auto-download turns this off).
Data folder:
    Windows  %APPDATA%\vcclient
    macOS    ~/Library/Application Support/vcclient
    Linux    ~/.local/share/vcclient

GPU
---
Choose the backend in "Advanced settings". The CPU alone works too.
    Windows  DirectML (any GPU with Direct3D 12, any vendor)
             On Windows 10 the bundled DirectML.dll is too old, so add a newer one yourself:
             open https://www.nuget.org/packages/Microsoft.AI.DirectML, click "Download package",
             rename the downloaded .nupkg to .zip, extract it, and copy bin\x64-win\DirectML.dll
             into the folder that contains vcclient-server.exe. Windows 11 does not need this.
             With more than one GPU, choose the one to use under "GPU" in "Advanced settings".
             The NPU of an Intel Core Ultra can be used as well (see "NPU" below).
    macOS    Metal (Apple silicon)
    Linux    TensorRT (NVIDIA GPUs). Besides the NVIDIA driver it needs NVIDIA's
             libraries (TensorRT for RTX 1.7 and the CUDA 12 runtime). They are
             distributed under NVIDIA's license terms and are not part of this
             package. To use them:
               1. Open "Advanced settings": the backend section shows
                  "GPU libraries (NVIDIA)".
               2. Check NVIDIA's license terms shown there, then press
                  "Download". About 90 MB is downloaded from NVIDIA's distribution
                  (PyPI) and kept in runtime/tensorrt of the data folder (about
                  210 MB).
               3. When the download has finished, tensorrt can be chosen as the
                  backend (no restart needed).
             If libtensorrt_rtx.so.1 and libcudart.so.12 are installed on the
             system, no download is needed. Without the NVIDIA driver TensorRT
             cannot be used even after the download.
             The downloaded libraries can be removed under "Data management" ->
             "GPU libraries (NVIDIA)".

NPU (Windows, experimental)
---------------------------
The NPU of an Intel Core Ultra processor can run the speech analysis (HuBERT); the
voice model stays on the GPU. This is off by default. In "Advanced settings", choose
the DirectML backend and set "Speech analysis (HuBERT)" to "NPU".
The first start takes longer because the model is compiled for the NPU.
It has not been tested on real NPU hardware yet.
It needs:
    - Windows 11 and an Intel Core Ultra processor with an NPU
    - an up-to-date Intel NPU driver
      https://www.intel.com/content/www/us/en/download/794734/intel-npu-driver-windows.html
    - the Visual C++ 2015-2022 Redistributable (x64), 14.42 or later; most PCs
      already have it
      https://aka.ms/vs/17/release/vc_redist.x64.exe
The folder openvino is for this (OpenVINO, Apache License 2.0). You can delete it if
you do not use the NPU.

Requirements
------------
    Windows  Windows 10/11 (x64, AVX2); the window needs the WebView2 runtime
             (part of Windows 11)
    macOS    Apple silicon, macOS 14 or later
    Linux    x86-64 (AVX2), glibc 2.39 or later, ALSA (libasound2); the window
             needs WebKitGTK 4.1 (Ubuntu: libwebkit2gtk-4.1-0)

The application is not code-signed.
    Windows  SmartScreen may warn: "More info" -> "Run anyway".
    macOS    The first time, right-click VCClient.app -> "Open". If macOS still
             refuses, run:  xattr -dr com.apple.quarantine VCClient.app

Licenses
--------
LICENSE.txt (this application, MIT) and THIRD-PARTY-LICENSES.txt. The same
information is shown in the application ("Licenses").
Voice models have their own terms of use.
