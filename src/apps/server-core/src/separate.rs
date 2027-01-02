//! 歌声の分離 (Spleeter 2stems): 変換の前の入力を、歌声とそれ以外 (伴奏) に分ける。歌声だけを変換し、伴奏は変換した声に
//! 合わせて遅らせて混ぜ直せる。
//!
//! モデルは 44.1 kHz のスペクトルの大きさを見て、歌声の割合 (マスク) を周波数ごとに出す。直近 [`WINDOW`] フレーム (3 秒) を
//! 見て、[`STEP`] フレーム (0.37 秒) ごとに計算し、[`AHEAD`] フレームだけ先の音も使う。歌声と伴奏を足すと、遅れた入力に戻る。
//!
//! ネットワークは `assets/vocals.xml` / `.bin` (`engines/rvc/tools/make_vocals_ir.py` が作る)。OpenVINO を使い、CPU か
//! Intel の NPU で計算する。
use crate::{denoise::test_sound, resample::Resampler};
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex32};
use rvcn::{NetDevice, NpuNet};
use std::{collections::VecDeque, path::Path, sync::Arc, time::Instant};

const XML: &str = include_str!("../assets/vocals.xml");
const WEIGHTS: &[u8] = include_bytes!("../assets/vocals.bin");

const RATE: u32 = 44_100;
const FFT: usize = 4096;
const HOP: usize = 1024;
const FREQS: usize = FFT / 2 + 1;
/// モデルが見る周波数の数 (低いほうから、11 kHz まで)。それより上は、上端の [`EDGE`] 個の平均で分ける。
const BINS: usize = 1024;
const EDGE: usize = 64;
const WINDOW: usize = 128;
const STEP: usize = 16;
const AHEAD: usize = 8;
/// 分離が加える遅れ (サンプル)。
const DELAY: usize = (STEP + AHEAD) * HOP + FFT - HOP;
/// NPU の結果が CPU とこれより違えば使わない (歌声の大きさの類似度。1 で同じ)。
const MIN_MATCH: f32 = 0.95;

/// 分離を動かす場所。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Npu,
}

impl Device {
    /// 設定 `separate_device` から。
    pub fn new(name: &str) -> Device {
        if name == "npu" {
            Device::Npu
        } else {
            Device::Cpu
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Device::Cpu => "cpu",
            Device::Npu => "npu",
        }
    }
}

/// スペクトルの大きさ [WINDOW][BINS] から、歌声と伴奏の割合 (同じ大きさ、0〜1)。
type Network = Box<dyn FnMut(&[f32], &mut [f32], &mut [f32]) -> Result<(), String> + Send>;

/// 歌声の割合: 2 つの割合を、それぞれの 2 乗で比べる。
fn share(voice: f32, music: f32) -> f32 {
    let (v, m) = (voice * voice + 1e-10, music * music + 1e-10);
    v / (v + m)
}

/// スペクトルに直し、ネットワークの結果で分けて、波形に戻す。
struct Splitter {
    window: Vec<f32>,
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
    /// 直近の入力。最後の 1 HOP は、先頭から `filled` 個だけが新しい。
    recent: Vec<f32>,
    filled: usize,
    /// 前に計算してから増えたフレームの数。
    fresh: usize,
    magnitudes: Vec<f32>,
    voice_mask: Vec<f32>,
    music_mask: Vec<f32>,
    /// まだ波形に戻していないフレーム (古い順に AHEAD + STEP 個)。
    spectra: Vec<Complex32>,
    overlap: Vec<f32>,
    /// できた歌声と、同じだけ遅らせた入力。
    voice: VecDeque<f32>,
    delayed: VecDeque<f32>,
    wave: Vec<f32>,
    spectrum: Vec<Complex32>,
}

impl Splitter {
    fn new() -> Splitter {
        let mut planner = RealFftPlanner::new();
        let mut s = Splitter {
            window: (0..FFT)
                .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / FFT as f32).cos())
                .collect(),
            forward: planner.plan_fft_forward(FFT),
            inverse: planner.plan_fft_inverse(FFT),
            recent: vec![0.0; FFT],
            filled: 0,
            fresh: 0,
            magnitudes: vec![0.0; WINDOW * BINS],
            voice_mask: vec![0.0; WINDOW * BINS],
            music_mask: vec![0.0; WINDOW * BINS],
            spectra: vec![Complex32::default(); (AHEAD + STEP) * FREQS],
            overlap: vec![0.0; FFT],
            voice: VecDeque::new(),
            delayed: VecDeque::new(),
            wave: vec![0.0; FFT],
            spectrum: vec![Complex32::default(); FREQS],
        };
        s.reset();
        s
    }

    fn reset(&mut self) {
        (self.filled, self.fresh) = (0, 0);
        self.recent.fill(0.0);
        self.magnitudes.fill(0.0);
        self.spectra.fill(Complex32::default());
        self.overlap.fill(0.0);
        self.voice.clear();
        self.voice.resize(STEP * HOP, 0.0);
        self.delayed.clear();
        self.delayed.resize(DELAY, 0.0);
    }

    /// `voice` と `music` に、`input` と同じ数を追記する ([`DELAY`] だけ遅れる)。
    fn process(
        &mut self,
        input: &[f32],
        voice: &mut Vec<f32>,
        music: &mut Vec<f32>,
        network: &mut Network,
    ) -> Result<(), String> {
        self.delayed.extend(input);
        let mut rest = input;
        while !rest.is_empty() {
            let (now, later) = rest.split_at(rest.len().min(HOP - self.filled));
            self.recent[FFT - HOP + self.filled..][..now.len()].copy_from_slice(now);
            self.filled += now.len();
            rest = later;
            if self.filled == HOP {
                self.filled = 0;
                self.frame()?;
                self.recent.copy_within(HOP.., 0);
                if self.fresh == STEP {
                    self.fresh = 0;
                    self.split(network)?;
                }
            }
        }
        for (v, x) in self
            .voice
            .drain(..input.len())
            .zip(self.delayed.drain(..input.len()))
        {
            voice.push(v);
            music.push(x - v);
        }
        Ok(())
    }

    /// 直近の FFT サンプルを、次のフレームとして加える。
    fn frame(&mut self) -> Result<(), String> {
        if self.fresh == 0 {
            self.magnitudes.copy_within(STEP * BINS.., 0);
            self.spectra.copy_within(STEP * FREQS.., 0);
        }
        for ((y, x), w) in self.wave.iter_mut().zip(&self.recent).zip(&self.window) {
            *y = x * w;
        }
        let spectrum = &mut self.spectra[(AHEAD + self.fresh) * FREQS..][..FREQS];
        self.forward
            .process(&mut self.wave, spectrum)
            .map_err(|e| e.to_string())?;
        let row = &mut self.magnitudes[(WINDOW - STEP + self.fresh) * BINS..][..BINS];
        for (m, s) in row.iter_mut().zip(&*spectrum) {
            *m = s.norm();
        }
        self.fresh += 1;
        Ok(())
    }

    /// ネットワークを 1 回計算し、古い STEP フレームを歌声の波形にする。
    fn split(&mut self, network: &mut Network) -> Result<(), String> {
        network(&self.magnitudes, &mut self.voice_mask, &mut self.music_mask)?;
        // 窓を 2 回掛けて 1/4 ずつずらして足すと 1.5 倍になる。逆変換は FFT 倍になる
        let scale = 1.0 / (1.5 * FFT as f32);
        for t in 0..STEP {
            let at = (WINDOW - AHEAD - STEP + t) * BINS;
            let (voice, music) = (
                &self.voice_mask[at..][..BINS],
                &self.music_mask[at..][..BINS],
            );
            let input = &self.spectra[t * FREQS..][..FREQS];
            let mut edge = 0.0;
            for (k, (y, x)) in self.spectrum.iter_mut().zip(input).enumerate() {
                let keep = if k < BINS {
                    let s = share(voice[k], music[k]);
                    if k >= BINS - EDGE {
                        edge += s / EDGE as f32;
                    }
                    s
                } else {
                    edge
                };
                *y = x * keep;
            }
            if !edge.is_finite() || self.spectrum.iter().any(|v| !v.re.is_finite()) {
                return Err("the result is not a number".into());
            }
            // 実数の波形では、両端の虚部は 0
            self.spectrum[0].im = 0.0;
            self.spectrum[FREQS - 1].im = 0.0;
            self.inverse
                .process(&mut self.spectrum, &mut self.wave)
                .map_err(|e| e.to_string())?;
            for ((o, y), w) in self.overlap.iter_mut().zip(&self.wave).zip(&self.window) {
                *o += y * w * scale;
            }
            self.voice.extend(&self.overlap[..HOP]);
            self.overlap.copy_within(HOP.., 0);
            self.overlap[FFT - HOP..].fill(0.0);
        }
        Ok(())
    }
}

/// 伴奏を、変換した声に合わせて出す。
struct Music {
    resampler: Resampler,
    /// 変換のあいだ待たせる音 (出力レート)。
    waiting: VecDeque<f32>,
    latency_sec: f64,
    gain: f32,
}

pub struct Separator {
    device: Device,
    description: String,
    network: Network,
    splitter: Splitter,
    rate: u32,
    up: Resampler,
    down: Resampler,
    music: Option<Music>,
    mixed: Vec<f32>,
    voice: Vec<f32>,
    rest: Vec<f32>,
}

impl Separator {
    /// モデル (実行ファイルに入っている) を読み込む。NPU では、コンパイルの結果を `cache_dir` に置いて使い回す
    /// (最初は数秒かかる)。
    pub fn new(rate: u32, device: Device, cache_dir: &Path) -> Result<Separator, String> {
        let (network, description) = match device {
            Device::Cpu => {
                let threads = std::thread::available_parallelism()
                    .map_or(1, |n| n.get() / 2)
                    .clamp(1, 4);
                let mut network = load(NetDevice::Cpu { threads }, None)?;
                let (_, ms) = measure(&mut network)?;
                (network, format!("CPU({threads} threads, {ms:.1} ms)"))
            }
            Device::Npu => {
                let mut network = load(NetDevice::Npu, Some(cache_dir))?;
                let (got, ms) = measure(&mut network)?;
                let (want, _) = measure(&mut load(NetDevice::Cpu { threads: 4 }, None)?)?;
                let similarity = cosine(&got, &want);
                if similarity.is_nan() || similarity < MIN_MATCH {
                    return Err(format!(
                        "NPU: the result differs from the processor's (match {similarity:.3}); \
                         update the Intel NPU driver or run the vocal separation on the processor"
                    ));
                }
                (network, format!("NPU({ms:.1} ms, match {similarity:.4})"))
            }
        };
        Ok(Separator::with(rate, device, description, network))
    }

    fn with(rate: u32, device: Device, description: String, network: Network) -> Separator {
        Separator {
            device,
            description,
            network,
            splitter: Splitter::new(),
            rate,
            up: Resampler::new(rate, RATE),
            down: Resampler::new(RATE, rate),
            music: None,
            mixed: Vec::new(),
            voice: Vec::new(),
            rest: Vec::new(),
        }
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// 動いている場所と、読み込んだときに測った 1 回 ([`STEP`] フレーム分) の時間。
    pub fn description(&self) -> &str {
        &self.description
    }

    /// 入力のレートを変える (変わったときは履歴も消す)。
    pub fn set_rate(&mut self, rate: u32) {
        if rate != self.rate {
            self.rate = rate;
            self.up = Resampler::new(rate, RATE);
            self.down = Resampler::new(RATE, rate);
            self.reset();
        }
    }

    /// 伴奏を混ぜる先のレートと、変換が加える遅れ。変わったときは、待っている伴奏を消して合わせ直す。
    pub fn set_output(&mut self, rate: u32, latency_sec: f64) {
        if self
            .music
            .as_ref()
            .is_none_or(|m| m.resampler.to_rate() != rate || m.latency_sec != latency_sec)
        {
            self.music = Some(Music {
                resampler: Resampler::new(RATE, rate),
                waiting: VecDeque::new(),
                latency_sec,
                gain: 0.0,
            });
            self.align();
        }
    }

    fn align(&mut self) {
        let down = self.down.delay_out() as f64 / self.rate as f64;
        if let Some(m) = &mut self.music {
            let rate = m.resampler.to_rate() as f64;
            let wait = (m.latency_sec + down) * rate - m.resampler.delay_out() as f64;
            m.resampler.reset();
            m.waiting.clear();
            m.waiting.resize(wait.round().max(0.0) as usize, 0.0);
            m.gain = 0.0;
        }
    }

    pub fn reset(&mut self) {
        self.splitter.reset();
        self.up.reset();
        self.down.reset();
        self.align();
    }

    /// 分離が加える遅れ (ms)。
    pub fn delay_ms(&self) -> f64 {
        (DELAY + self.up.delay_out()) as f64 * 1000.0 / RATE as f64
            + self.down.delay_out() as f64 * 1000.0 / self.rate as f64
    }

    /// 1 ブロック (10 ms の倍数) を、その中の歌声に置き換える。伴奏は [`Separator::add_music`] まで取っておく。
    pub fn process(&mut self, samples: &mut Vec<f32>) -> Result<(), String> {
        self.mixed.clear();
        self.voice.clear();
        self.rest.clear();
        self.up.process(samples, &mut self.mixed);
        let split = self.splitter.process(
            &self.mixed,
            &mut self.voice,
            &mut self.rest,
            &mut self.network,
        );
        if split.is_err() {
            self.reset(); // 途中で止まったので、続きからは計算できない
            return split;
        }
        samples.clear();
        self.down.process(&self.voice, samples);
        if let Some(m) = &mut self.music {
            self.mixed.clear();
            m.resampler.process(&self.rest, &mut self.mixed);
            m.waiting.extend(&self.mixed);
        }
        Ok(())
    }

    /// 変換した 1 ブロックに、同じ時刻の伴奏を足す。`gain`: 伴奏の音量 (1 で元のまま。変わったときは、なめらかに移る)。
    pub fn add_music(&mut self, block: &mut [f32], gain: f32) {
        let Some(m) = &mut self.music else { return };
        let n = block.len().min(m.waiting.len());
        let step = (gain - m.gain) / block.len().max(1) as f32;
        for (i, (y, x)) in block.iter_mut().zip(m.waiting.drain(..n)).enumerate() {
            *y += x * (m.gain + step * (i + 1) as f32);
        }
        m.gain = gain;
    }
}

fn load(device: NetDevice, cache_dir: Option<&Path>) -> Result<Network, String> {
    let dims: [i64; 4] = [1, 1, WINDOW as i64, BINS as i64];
    let what = match device {
        NetDevice::Npu => "NPU",
        NetDevice::Cpu { .. } => "CPU",
    };
    let mut net = NpuNet::new(
        XML,
        WEIGHTS,
        &[("mag", &dims)],
        &[("vocals", &dims), ("music", &dims)],
        device,
        cache_dir,
    )
    .map_err(|e| format!("{what}: {}", e.message()))?;
    Ok(Box::new(move |magnitudes, voice, music| {
        net.input(0).copy_from_slice(magnitudes);
        net.run().map_err(|e| format!("{what}: {}", e.message()))?;
        voice.copy_from_slice(net.output(0));
        music.copy_from_slice(net.output(1));
        Ok(())
    }))
}

/// 決まった音を計算させる。返すのは、歌声とされたスペクトルの大きさと、1 回の時間 (ms、中央値)。
fn measure(network: &mut Network) -> Result<(Vec<f32>, f64), String> {
    let mut splitter = Splitter::new();
    let sound = test_sound((WINDOW + STEP) * HOP, RATE as f32);
    let mut magnitudes = Vec::new();
    let mut keep: Network = Box::new(|_, v, m| {
        v.fill(1.0);
        m.fill(1.0);
        Ok(())
    });
    splitter.process(&sound, &mut Vec::new(), &mut Vec::new(), &mut keep)?;
    magnitudes.extend_from_slice(&splitter.magnitudes);
    let (mut voice, mut music) = (vec![0.0; WINDOW * BINS], vec![0.0; WINDOW * BINS]);
    let mut times = Vec::new();
    for _ in 0..5 {
        let t = Instant::now();
        network(&magnitudes, &mut voice, &mut music)?;
        times.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(f64::total_cmp);
    for ((m, v), a) in magnitudes.iter_mut().zip(&voice).zip(&music) {
        *m *= share(*v, *a);
    }
    Ok((magnitudes, times[times.len() / 2]))
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (a, b) in a.iter().zip(b) {
        let (a, b) = (*a as f64, *b as f64);
        ab += a * b;
        aa += a * a;
        bb += b * b;
    }
    (ab / (aa * bb).sqrt()) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// いつも同じ割合を答えるネットワーク。
    fn constant(voice: f32, music: f32) -> Network {
        Box::new(move |_, v, m| {
            v.fill(voice);
            m.fill(music);
            Ok(())
        })
    }

    fn sound(seconds: f32, rate: u32) -> Vec<f32> {
        test_sound((seconds * rate as f32) as usize / 100 * 100, rate as f32)
    }

    fn split(input: &[f32], block: usize, mut network: Network) -> (Vec<f32>, Vec<f32>) {
        let (mut s, mut voice, mut music) = (Splitter::new(), Vec::new(), Vec::new());
        for b in input.chunks(block) {
            s.process(b, &mut voice, &mut music, &mut network).unwrap();
        }
        assert_eq!((voice.len(), music.len()), (input.len(), input.len()));
        (voice, music)
    }

    #[test]
    fn voice_and_music_add_up_to_the_delayed_input() {
        let input = sound(3.0, RATE);
        for (network, part) in [((1.0, 0.0), 1.0), ((0.0, 1.0), 0.0), ((0.6, 0.6), 0.5)] {
            let (voice, music) = split(&input, 4_410, constant(network.0, network.1));
            for (i, x) in input[..input.len() - DELAY].iter().enumerate() {
                let (v, m) = (voice[DELAY + i], music[DELAY + i]);
                assert!((v - part * x).abs() < 1e-4, "{i}: {v} {x}");
                assert!((v + m - x).abs() < 1e-6);
            }
            assert!(voice[..DELAY].iter().all(|v| v.abs() < 1e-4));
        }
    }

    /// 分けるのは、ネットワークが答えた時刻の、答えた周波数。まとめる数では変わらない。
    #[test]
    fn masks_apply_to_their_own_frames() {
        // 大きいフレームだけを歌声とする
        let loud = || -> Network {
            Box::new(|x, v, m| {
                for ((x, v), m) in x
                    .chunks_exact(BINS)
                    .zip(v.chunks_exact_mut(BINS))
                    .zip(m.chunks_exact_mut(BINS))
                {
                    let keep = x.iter().cloned().fold(0.0, f32::max) > 100.0;
                    v.fill(keep as u8 as f32);
                    m.fill(!keep as u8 as f32);
                }
                Ok(())
            })
        };
        let tone = |i: usize| (i as f32 * 0.1).sin() * if i % 40_000 < 20_000 { 0.5 } else { 0.01 };
        let input: Vec<f32> = (0..160_000).map(tone).collect();
        let (voice, _) = split(&input, 441, loud());
        for start in [40_000, 80_000] {
            let level = |from: usize| {
                let part = &voice[DELAY + from..][..8_000];
                (part.iter().map(|v| v * v).sum::<f32>() / 8_000.0).sqrt()
            };
            assert!((level(start + 6_000) - 0.3535).abs() < 0.01);
            assert!(level(start + 26_000) < 1e-3);
        }
        for block in [1, 1_000, 22_050, 100_000] {
            assert_eq!(split(&input, block, loud()).0, voice);
        }
    }

    /// 変換 (ここでは、ただ遅らせるだけ) の後に伴奏を足すと、元の音に戻る。
    #[test]
    fn music_meets_the_converted_voice() {
        for (rate, out_rate) in [(48_000u32, 48_000u32), (44_100, 48_000), (48_000, 40_000)] {
            let mut s = Separator::with(rate, Device::Cpu, String::new(), constant(0.6, 0.6));
            let latency = 0.07;
            s.set_output(out_rate, latency);
            let input = sound(4.0, rate);
            let (block, out_block) = (rate as usize / 4, out_rate as usize / 4);
            let mut convert = Resampler::new(rate, out_rate);
            let hold = (latency * out_rate as f64).round() as usize - convert.delay_out();
            let mut held: VecDeque<f32> = vec![0.0; hold].into();
            let (mut out, mut voice_only) = (Vec::new(), Vec::new());
            for b in input.chunks_exact(block) {
                let mut b = b.to_vec();
                s.process(&mut b).unwrap();
                assert_eq!(b.len(), block);
                let mut converted = Vec::new();
                convert.process(&b, &mut converted);
                held.extend(&converted);
                let mut y: Vec<f32> = held.drain(..out_block).collect();
                voice_only.extend_from_slice(&y);
                s.add_music(&mut y, 1.0);
                out.extend(y);
            }
            // 伴奏は歌声と同じ割合なので、足すと 2 倍になる。ずれていれば合わない
            let from = out_rate as usize * 3 / 2;
            let (mut wrong, mut total) = (0.0, 0.0);
            for (y, v) in out[from..].iter().zip(&voice_only[from..]) {
                wrong += (y - 2.0 * v).powi(2);
                total += y * y;
            }
            // 1 サンプルに満たないずれと、変換の回数による帯域の端の違いは残る。3 サンプルずれると 0.02 を超える
            assert!(wrong < 1e-2 * total, "{rate} {out_rate}: {}", wrong / total);
            s.reset();
            let mut quiet = vec![0.0; out_block];
            s.add_music(&mut quiet, 1.0);
            assert!(quiet.iter().all(|v| *v == 0.0));
        }
    }

    #[test]
    fn a_broken_result_is_an_error() {
        let mut s = Separator::with(48_000, Device::Cpu, String::new(), constant(f32::NAN, 1.0));
        let mut error = None;
        for _ in 0..4 {
            error = error.or(s.process(&mut vec![0.1; 12_000]).err());
        }
        assert!(error.unwrap().contains("not a number"));
    }

    #[test]
    fn device_follows_the_setting() {
        assert_eq!(Device::new("cpu"), Device::Cpu);
        assert_eq!(Device::new("npu"), Device::Npu);
    }

    #[cfg(not(windows))]
    #[test]
    fn needs_windows() {
        for device in [Device::Cpu, Device::Npu] {
            let e = Separator::new(48_000, device, Path::new("")).err().unwrap();
            assert!(e.contains("Windows"), "{e}");
        }
    }
}
