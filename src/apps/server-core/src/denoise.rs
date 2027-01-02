//! ノイズ除去 (DeepFilterNet3): 変換の前の入力から、声以外の音を取り除く。
//!
//! モデルは 48 kHz・10 ms 単位で動く。入力がほかのレートなら、前後で周波数変換する。入力のブロックは 10 ms の倍数なので、
//! 渡した数と同じ数が返る。出てくる音は [`Denoiser::delay_ms`] だけ遅れる (STFT の窓とモデルの先読み)。
//!
//! CPU では deep_filter crate の実装 (tract) をそのまま使い、10 ms ずつ計算する。NPU では、同じネットワークを OpenVINO の
//! 形にしたもの (`assets/denoise.xml` / `.bin`。`engines/rvc/tools/make_denoise_ir.py` が作る) を 1 ブロック分まとめて
//! 計算し、その前後の計算 ([`Batch`]) は CPU で行う。
use crate::resample::Resampler;
use df::{
    Complex32, DFState,
    tract::{DfParams, DfTract, RuntimeParams},
};
use ndarray::{ArrayView2, ArrayViewMut2};
use rvcn::NpuNet;
use std::{path::Path, time::Instant};

const NPU_XML: &str = include_str!("../assets/denoise.xml");
const NPU_WEIGHTS: &[u8] = include_bytes!("../assets/denoise.bin");

/// 局所 SNR (dB) がこれより低いフレームには声が無いとみて消し、[`CLEAN_DB`] より高いフレームはそのまま通す
/// (公式のコマンド deep-filter の既定値)。
const NO_VOICE_DB: f32 = -15.0;
const CLEAN_DB: f32 = 35.0;
/// NPU の結果が CPU とこれより違えば使わない (取り除いた音どうしの類似度。1 で同じ)。
const MIN_MATCH: f32 = 0.95;

/// ノイズ除去を動かす場所。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
    /// Intel の NPU。1 回に計算する長さ (10 ms 単位) はコンパイルのときに決まるので、その長さのブロックだけを渡せる。
    Npu {
        frames: usize,
    },
}

impl Device {
    /// 設定 `denoise_device` と、ブロックの長さから。
    pub fn new(name: &str, block_ms: u32) -> Device {
        match name {
            "npu" => Device::Npu {
                frames: block_ms as usize / 10,
            },
            _ => Device::Cpu,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Device::Cpu => "cpu",
            Device::Npu { .. } => "npu",
        }
    }
}

enum Model {
    Cpu {
        model: Box<DfTract>,
        /// 読み込んだ直後の状態 (履歴を消すときに、ここから写す)。
        fresh: Box<DfTract>,
    },
    Npu(Box<OnNpu>),
}

pub struct Denoiser {
    device: Device,
    description: String,
    rate: u32,
    limit_db: f32,
    model: Model,
    /// モデルのレートと、モデルが加える遅れ (サンプル)。
    model_rate: u32,
    model_delay: usize,
    up: Resampler,
    down: Resampler,
    noisy: Vec<f32>,
    clean: Vec<f32>,
}

impl Denoiser {
    /// モデル (実行ファイルに入っている) を読み込む。`limit_db`: 下げる量の上限 (100 では上限なし)。
    /// NPU では、コンパイルの結果を `cache_dir` に置いて使い回す (最初は数秒かかる)。
    pub fn new(
        rate: u32,
        limit_db: f32,
        device: Device,
        cache_dir: &Path,
    ) -> Result<Denoiser, String> {
        let params = RuntimeParams::default_with_ch(1)
            .with_atten_lim(limit_db)
            .with_thresholds(NO_VOICE_DB, CLEAN_DB, CLEAN_DB);
        let mut fresh = DfTract::new(DfParams::default(), &params).map_err(|e| format!("{e:#}"))?;
        let model_rate = fresh.sr as u32;
        let model_delay = fresh.fft_size - fresh.hop_size + fresh.lookahead * fresh.hop_size;
        let (model, description) = match device {
            Device::Cpu => {
                let fresh = Box::new(fresh);
                let model = fresh.clone();
                (Model::Cpu { model, fresh }, "CPU".to_string())
            }
            Device::Npu { frames } => {
                let mut npu = OnNpu::new(&fresh, frames, cache_dir)?;
                let (similarity, ms) = npu.compare(&mut fresh, model_delay)?;
                npu.batch.set_limit_db(limit_db);
                let description = format!("NPU({ms:.1} ms, match {similarity:.4})");
                (Model::Npu(Box::new(npu)), description)
            }
        };
        Ok(Denoiser {
            device,
            description,
            rate,
            limit_db,
            model,
            model_rate,
            model_delay,
            up: Resampler::new(rate, model_rate),
            down: Resampler::new(model_rate, rate),
            noisy: Vec::new(),
            clean: Vec::new(),
        })
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// 動いている場所。NPU では、読み込んだときに測った 1 ブロックの時間と、CPU の結果との類似度も。
    pub fn description(&self) -> &str {
        &self.description
    }

    /// 入力のレートを変える (変わったときは履歴も消す)。
    pub fn set_rate(&mut self, rate: u32) {
        if rate != self.rate {
            self.rate = rate;
            self.up = Resampler::new(rate, self.model_rate);
            self.down = Resampler::new(self.model_rate, rate);
            self.reset();
        }
    }

    pub fn set_limit_db(&mut self, limit_db: f32) {
        if limit_db != self.limit_db {
            self.limit_db = limit_db;
            match &mut self.model {
                Model::Cpu { model, fresh } => {
                    model.set_atten_lim(limit_db);
                    fresh.set_atten_lim(limit_db);
                }
                Model::Npu(npu) => npu.batch.set_limit_db(limit_db),
            }
        }
    }

    pub fn reset(&mut self) {
        match &mut self.model {
            Model::Cpu { model, fresh } => *model = fresh.clone(),
            Model::Npu(npu) => npu.batch.reset(),
        }
        self.up.reset();
        self.down.reset();
    }

    /// ノイズ除去が加える遅れ (ms)。
    pub fn delay_ms(&self) -> f64 {
        (self.model_delay + self.up.delay_out()) as f64 * 1000.0 / self.model_rate as f64
            + self.down.delay_out() as f64 * 1000.0 / self.rate as f64
    }

    /// 1 ブロック (10 ms の倍数。NPU では決めた長さ) を、ノイズを除いた音に置き換える。
    pub fn process(&mut self, samples: &mut Vec<f32>) -> Result<(), String> {
        self.noisy.clear();
        self.up.process(samples, &mut self.noisy);
        self.clean.resize(self.noisy.len(), 0.0);
        match &mut self.model {
            Model::Cpu { model, .. } => on_cpu(model, &self.noisy, &mut self.clean)?,
            Model::Npu(npu) => npu.process(&self.noisy, &mut self.clean)?,
        }
        samples.clear();
        self.down.process(&self.clean, samples);
        Ok(())
    }
}

fn on_cpu(model: &mut DfTract, noisy: &[f32], clean: &mut [f32]) -> Result<(), String> {
    let hop = model.hop_size;
    debug_assert_eq!(noisy.len() % hop, 0);
    for (x, y) in noisy.chunks_exact(hop).zip(clean.chunks_exact_mut(hop)) {
        let x = ArrayView2::from_shape((1, hop), x).map_err(|e| e.to_string())?;
        let y = ArrayViewMut2::from_shape((1, hop), y).map_err(|e| e.to_string())?;
        model.process(x, y).map_err(|e| format!("{e:#}"))?;
    }
    Ok(())
}

/// ネットワークの入力の先頭に付ける、前のフレームの数 (帯域の特徴 / スペクトルの特徴) と、GRU の状態の大きさ。
const OLD_ERB: usize = 2;
const OLD_SPEC: usize = 6;
const GRU: [i64; 3] = [1, 5, 256];
/// 平均の 2 乗がこれより小さいフレームが [`SILENT_FRAMES`] を超えて続いたら、無音を出す。
const SILENCE: f32 = 1e-7;
const SILENT_FRAMES: u32 = 5;

/// ネットワークの入力: 帯域の特徴、スペクトルの特徴 (実部、虚部)、GRU の状態。
type Inputs = [Vec<f32>; 3];
/// ネットワークの出力: 帯域ごとのゲイン、低いほうの周波数のフィルタの係数、局所 SNR、次の GRU の状態。
type Outputs = [Vec<f32>; 4];

/// ネットワークの前後の計算。[`DfTract::process`] と同じことを、`frames` フレーム (10 ms 単位) まとめて行う。
struct Batch {
    frames: usize,
    hop: usize,
    freqs: usize,
    bands: usize,
    /// フィルタを掛ける周波数の数 (低いほうから)、フィルタの長さ、先読み (フレーム)。
    bins: usize,
    order: usize,
    lookahead: usize,
    /// 特徴を正規化する移動平均の係数。
    alpha: f32,
    /// 混ぜて残す、元の音の割合。
    limit: Option<f32>,
    fresh: DFState,
    state: DFState,
    /// 入力のスペクトル (前の `order - 1` フレームと、新しい `frames` フレーム)。
    spectrum: Vec<Complex32>,
    silent: u32,
    mute: Vec<bool>,
    inputs: Inputs,
    outputs: Outputs,
    feature: Vec<Complex32>,
    enhanced: Vec<Complex32>,
}

impl Batch {
    /// `model`: 読み込んだ直後のもの。大きさと、最初の状態を写す。
    fn new(model: &DfTract, frames: usize) -> Batch {
        let (freqs, bands, bins, order) =
            (model.n_freqs, model.nb_erb, model.nb_df, model.df_order);
        let gru = GRU.iter().product::<i64>() as usize;
        Batch {
            frames,
            hop: model.hop_size,
            freqs,
            bands,
            bins,
            order,
            lookahead: model.lookahead,
            alpha: model.alpha,
            limit: None,
            fresh: model.df_states[0].clone(),
            state: model.df_states[0].clone(),
            spectrum: vec![Complex32::default(); (order - 1 + frames) * freqs],
            silent: 0,
            mute: vec![false; frames],
            inputs: [
                vec![0.0; (OLD_ERB + frames) * bands],
                vec![0.0; 2 * (OLD_SPEC + frames) * bins],
                vec![0.0; gru],
            ],
            outputs: [
                vec![0.0; frames * bands],
                vec![0.0; frames * bins * order * 2],
                vec![0.0; frames],
                vec![0.0; gru],
            ],
            feature: vec![Complex32::default(); bins],
            enhanced: vec![Complex32::default(); freqs],
        }
    }

    fn set_limit_db(&mut self, limit_db: f32) {
        self.limit = (limit_db < 100.0).then(|| 10f32.powf(-limit_db / 20.0));
    }

    fn reset(&mut self) {
        self.state = self.fresh.clone();
        self.spectrum.fill(Complex32::default());
        self.silent = 0;
        for v in &mut self.inputs {
            v.fill(0.0);
        }
    }

    fn process(
        &mut self,
        noisy: &[f32],
        clean: &mut [f32],
        mut network: impl FnMut(&Inputs, &mut Outputs) -> Result<(), String>,
    ) -> Result<(), String> {
        let (frames, hop, freqs) = (self.frames, self.hop, self.freqs);
        let (bands, bins, order) = (self.bands, self.bins, self.order);
        if noisy.len() != frames * hop || clean.len() != noisy.len() {
            return Err(format!(
                "a block of {} samples instead of {}",
                noisy.len(),
                frames * hop
            ));
        }
        let [erb, spec, _] = &mut self.inputs;
        let (re, im) = spec.split_at_mut((OLD_SPEC + frames) * bins);
        self.spectrum.copy_within(frames * freqs.., 0);
        erb.copy_within(frames * bands.., 0);
        re.copy_within(frames * bins.., 0);
        im.copy_within(frames * bins.., 0);
        for (t, x) in noisy.chunks_exact(hop).enumerate() {
            let power = x.iter().map(|v| v * v).sum::<f32>() / hop as f32;
            self.silent = if power < SILENCE {
                self.silent.saturating_add(1)
            } else {
                0
            };
            self.mute[t] = self.silent > SILENT_FRAMES;
            // 無音の間は移動平均を止める (動かすと、声が戻った直後の特徴が大きくずれる)
            let alpha = if self.mute[t] { 1.0 } else { self.alpha };
            let s = &mut self.spectrum[(order - 1 + t) * freqs..][..freqs];
            self.state.analysis(x, s);
            let row = &mut erb[(OLD_ERB + t) * bands..][..bands];
            self.state.feat_erb(s, alpha, row);
            self.state.feat_cplx(&s[..bins], alpha, &mut self.feature);
            let at = (OLD_SPEC + t) * bins;
            for (i, c) in self.feature.iter().enumerate() {
                re[at + i] = c.re;
                im[at + i] = c.im;
            }
        }
        network(&self.inputs, &mut self.outputs)?;
        if self.outputs.iter().flatten().any(|v| !v.is_finite()) {
            return Err("the result is not a number".into());
        }
        let [gains, coefs, snr, gru] = &self.outputs;
        self.inputs[2].copy_from_slice(gru);
        for (t, y) in clean.chunks_exact_mut(hop).enumerate() {
            // このフレームまでの `order` フレーム。計算するのは、先読みの分だけ前のフレーム
            let window = &self.spectrum[t * freqs..][..order * freqs];
            let now = &window[(order - 1 - self.lookahead) * freqs..][..freqs];
            let out = &mut self.enhanced;
            out.copy_from_slice(now);
            if snr[t] < NO_VOICE_DB {
                out.fill(Complex32::default());
            } else if snr[t] <= CLEAN_DB {
                self.state.apply_mask(out, &gains[t * bands..][..bands]);
                let low = &mut out[..bins];
                low.fill(Complex32::default());
                let coefs = &coefs[t * bins * order * 2..][..bins * order * 2];
                for (o, s) in window.chunks_exact(freqs).enumerate() {
                    for ((y, s), c) in low.iter_mut().zip(s).zip(coefs.chunks_exact(order * 2)) {
                        *y += s * Complex32::new(c[2 * o], c[2 * o + 1]);
                    }
                }
            }
            if let Some(limit) = self.limit {
                for (y, x) in out.iter_mut().zip(now) {
                    *y = *y * (1.0 - limit) + x * limit;
                }
            }
            self.state.synthesis(out, y);
            if self.mute[t] {
                y.fill(0.0);
            }
        }
        Ok(())
    }
}

struct OnNpu {
    net: NpuNet,
    batch: Batch,
}

impl OnNpu {
    fn new(model: &DfTract, frames: usize, cache_dir: &Path) -> Result<OnNpu, String> {
        let batch = Batch::new(model, frames);
        let size = |v: usize| v as i64;
        let (t, bands, bins) = (size(frames), size(batch.bands), size(batch.bins));
        let net = NpuNet::new(
            NPU_XML,
            NPU_WEIGHTS,
            &[
                ("feat_erb", &[1, 1, size(OLD_ERB) + t, bands]),
                ("feat_spec", &[1, 2, size(OLD_SPEC) + t, bins]),
                ("state", &GRU),
            ],
            &[
                ("mask", &[1, 1, t, bands]),
                ("coefs", &[1, t, bins, size(batch.order) * 2]),
                ("lsnr", &[1, t, 1]),
                ("state_out", &GRU),
            ],
            Some(cache_dir),
        )
        .map_err(|e| format!("NPU: {}", e.message()))?;
        Ok(OnNpu { net, batch })
    }

    fn process(&mut self, noisy: &[f32], clean: &mut [f32]) -> Result<(), String> {
        let net = &mut self.net;
        self.batch
            .process(noisy, clean, |inputs, outputs| {
                for (i, v) in inputs.iter().enumerate() {
                    net.input(i).copy_from_slice(v);
                }
                net.run().map_err(|e| e.message().to_string())?;
                for (i, v) in outputs.iter_mut().enumerate() {
                    v.copy_from_slice(net.output(i));
                }
                Ok(())
            })
            .map_err(|e| format!("NPU: {e}"))
    }

    /// 同じ音を CPU でも処理して比べる。返すのは、取り除いた音どうしの類似度と、1 ブロックの時間 (ms、中央値)。
    /// 違いすぎれば失敗にする (計算の精度や、ドライバの問題で壊れた音を出さないように)。終わったら履歴は消してある。
    fn compare(&mut self, cpu: &mut DfTract, delay: usize) -> Result<(f32, f64), String> {
        let block = self.batch.frames * self.batch.hop;
        let noisy = test_sound((2 * cpu.sr).div_ceil(block) * block, cpu.sr as f32);
        cpu.set_atten_lim(100.0);
        let mut want = vec![0.0; noisy.len()];
        on_cpu(cpu, &noisy, &mut want)?;
        let mut got = vec![0.0; noisy.len()];
        let mut times = Vec::new();
        for (x, y) in noisy.chunks_exact(block).zip(got.chunks_exact_mut(block)) {
            let t = Instant::now();
            self.process(x, y)?;
            times.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        self.batch.reset();
        times.sort_by(f64::total_cmp);
        let similarity = removed_match(&noisy, &want, &got, delay);
        if similarity.is_nan() || similarity < MIN_MATCH {
            return Err(format!(
                "NPU: the result differs from the processor's (match {similarity:.3}); \
                 update the Intel NPU driver or run the noise removal on the processor"
            ));
        }
        Ok((similarity, times[times.len() / 2]))
    }
}

/// `a` と `b` が `noisy` から取り除いた音の類似度 (コサイン)。
fn removed_match(noisy: &[f32], a: &[f32], b: &[f32], delay: usize) -> f32 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for ((x, a), b) in noisy.iter().zip(&a[delay..]).zip(&b[delay..]) {
        let (a, b) = ((x - a) as f64, (x - b) as f64);
        ab += a * b;
        aa += a * a;
        bb += b * b;
    }
    (ab / (aa * bb).sqrt()) as f32
}

/// 比べるときに使う音: 声に似た音 (高さの動く、区切れのある母音) と雑音。
fn test_sound(n: usize, rate: f32) -> Vec<f32> {
    use std::f32::consts::TAU;
    let (mut phase, mut seed) = (0f32, 1u32);
    (0..n)
        .map(|i| {
            let t = i as f32 / rate;
            let pitch = 130.0 + 25.0 * (TAU * 0.7 * t).sin();
            phase = (phase + pitch / rate).fract();
            let (first, second) = (
                600.0 + 200.0 * (TAU * 1.3 * t).sin(),
                1600.0 + 500.0 * (TAU * 0.9 * t).sin(),
            );
            let voice: f32 = (1..30)
                .map(|k| {
                    let f = k as f32 * pitch;
                    let near = |c: f32, w: f32| (-((f - c) / w).powi(2)).exp();
                    let level = 0.05 + near(first, 150.0) + 0.6 * near(second, 200.0);
                    level / (k as f32).sqrt() * (TAU * k as f32 * phase).sin()
                })
                .sum();
            let open = (TAU * 3.0 * t).sin().max(0.0).sqrt();
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = (seed >> 8) as f32 / (1 << 23) as f32 - 1.0;
            0.12 * open * voice + 0.03 * noise
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize) -> Vec<f32> {
        let mut state = 1u32;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / (1 << 23) as f32 * 0.1 - 0.1
            })
            .collect()
    }

    fn cpu() -> Denoiser {
        Denoiser::new(48_000, 100.0, Device::Cpu, Path::new("")).unwrap()
    }

    fn fresh_model() -> DfTract {
        DfTract::new(DfParams::default(), &RuntimeParams::default_with_ch(1)).unwrap()
    }

    fn run(d: &mut Denoiser, input: &[f32], block: usize) -> Vec<f32> {
        let mut out = Vec::new();
        for b in input.chunks_exact(block) {
            let mut b = b.to_vec();
            d.process(&mut b).unwrap();
            assert_eq!(b.len(), block);
            out.extend(b);
        }
        out
    }

    fn db(x: &[f32]) -> f32 {
        10.0 * (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-12).log10()
    }

    #[test]
    fn removes_noise_at_every_rate() {
        let mut d = cpu();
        assert_eq!(d.delay_ms(), 30.0);
        for rate in [16_000u32, 44_100, 48_000] {
            d.set_rate(rate);
            let (second, block) = (rate as usize, rate as usize / 100);
            let input = noise(3 * second);
            let out = run(&mut d, &input, 25 * block);
            let (before, after) = (db(&input[second..]), db(&out[second..]));
            assert!(after < before - 25.0, "{rate}: {before} -> {after} dB");
            // 区切り方では変わらず、履歴を消せば同じ結果になる
            d.reset();
            assert_eq!(run(&mut d, &input, block), out[..]);
        }
    }

    #[test]
    fn limit_keeps_some_of_the_noise() {
        let mut d = cpu();
        d.set_limit_db(12.0);
        let input = noise(3 * 48_000);
        let out = run(&mut d, &input, 4_800);
        let change = db(&out[48_000..]) - db(&input[48_000..]);
        assert!((-13.0..-10.0).contains(&change), "{change} dB");
    }

    /// 比べる音は、声の部分は残り、雑音は取り除かれるもの (全部残る / 全部消える音では、壊れた結果を見分けられない)。
    #[test]
    fn test_sound_is_partly_kept() {
        let noisy = test_sound(2 * 48_000, 48_000.0);
        assert!(noisy.iter().all(|v| v.abs() < 1.0));
        let mut clean = vec![0.0; noisy.len()];
        on_cpu(&mut fresh_model(), &noisy, &mut clean).unwrap();
        let change = db(&clean[1440..]) - db(&noisy[..noisy.len() - 1440]);
        assert!((-6.0..-0.2).contains(&change), "{change} dB");
        let pass = [vec![0.0; 1440], noisy[..noisy.len() - 1440].to_vec()].concat();
        let nothing = vec![0.0; noisy.len()];
        assert!(removed_match(&noisy, &clean, &clean, 1440) > 0.9999);
        for wrong in [pass, nothing] {
            let m = removed_match(&noisy, &clean, &wrong, 1440);
            assert!(m.is_nan() || m < 0.8, "{m}");
        }
    }

    /// ネットワークの前後の計算: 何もしないゲインと係数では、入力が 30 ms 遅れて出る。まとめる数では変わらない。
    #[test]
    fn batch_keeps_the_sound_in_place() {
        let model = fresh_model();
        let input = test_sound(48_000, 48_000.0);
        let run = |frames: usize, snr: f32, limit_db: f32| {
            let mut b = Batch::new(&model, frames);
            b.set_limit_db(limit_db);
            let (bins, order, lookahead) = (b.bins, b.order, b.lookahead);
            let mut out = vec![0.0; input.len()];
            let block = frames * b.hop;
            for (x, y) in input.chunks_exact(block).zip(out.chunks_exact_mut(block)) {
                b.process(x, y, |_, o| {
                    o[0].fill(1.0);
                    o[1].fill(0.0);
                    for t in 0..frames * bins {
                        o[1][(t * order + order - 1 - lookahead) * 2] = 1.0;
                    }
                    o[2].fill(snr);
                    Ok(())
                })
                .unwrap();
            }
            out
        };
        for frames in [1, 2, 25, 100] {
            for snr in [0.0, 40.0] {
                let out = run(frames, snr, 100.0);
                for (x, y) in input.iter().zip(&out[1440..]) {
                    assert!((x - y).abs() < 1e-5, "{frames} {snr}: {x} {y}");
                }
            }
            // 声が無いとされたフレームは消え、上限があればその分だけ残る
            assert!(run(frames, -20.0, 100.0).iter().all(|v| *v == 0.0));
            let change = db(&run(frames, -20.0, 20.0)[1440..]) - db(&input[..46_560]);
            assert!((-20.1..-19.9).contains(&change), "{change} dB");
        }
    }

    /// 特徴は [`DfTract`] が作るものと同じ (1 フレームずつでも、まとめても)。無音のあとで平均がずれない。
    #[test]
    fn batch_features_do_not_depend_on_the_block() {
        let model = fresh_model();
        let mut input = test_sound(48_000, 48_000.0);
        input[24_000..36_000].fill(0.0);
        let features = |frames: usize| {
            let mut b = Batch::new(&model, frames);
            let (mut all, mut out) = (Vec::new(), vec![0.0; frames * b.hop]);
            for x in input.chunks_exact(frames * b.hop) {
                let bands = b.bands;
                b.process(x, &mut out, |i, _| {
                    all.extend_from_slice(&i[0][OLD_ERB * bands..]);
                    Ok(())
                })
                .unwrap();
            }
            all
        };
        let (one, many) = (features(1), features(25));
        assert_eq!(one, many);
        let peak = |from: usize, to: usize| {
            one[from * 32..to * 32]
                .iter()
                .fold(0f32, |m, v| m.max(v.abs()))
        };
        // 無音のあと (75 フレーム目から) の特徴は、無音の前と同じくらいの大きさ
        assert!(
            peak(76, 100) < 1.3 * peak(0, 50),
            "{} {}",
            peak(76, 100),
            peak(0, 50)
        );
    }

    #[test]
    fn device_follows_the_setting() {
        assert_eq!(Device::new("cpu", 250), Device::Cpu);
        assert_eq!(Device::new("npu", 250), Device::Npu { frames: 25 });
    }

    /// NPU が無いこの環境では、理由つきで失敗する (黙って CPU に切り替えない)。
    #[cfg(not(windows))]
    #[test]
    fn npu_needs_windows() {
        let d = Denoiser::new(48_000, 24.0, Device::Npu { frames: 25 }, Path::new(""));
        let e = d.err().unwrap();
        assert!(e.contains("NPU") && e.contains("Windows"), "{e}");
    }
}
