//! ノイズ除去 (DeepFilterNet3): 変換の前の入力から、声以外の音を取り除く。
//!
//! モデルは 48 kHz・10 ms 単位で動く。入力がほかのレートなら、前後で周波数変換する。入力のブロックは 10 ms の倍数なので、
//! 渡した数と同じ数が返る。出てくる音は [`Denoiser::delay_ms`] だけ遅れる (STFT の窓とモデルの先読み)。
use crate::resample::Resampler;
use df::tract::{DfParams, DfTract, RuntimeParams};
use ndarray::{ArrayView2, ArrayViewMut2};

pub struct Denoiser {
    rate: u32,
    limit_db: f32,
    model: DfTract,
    /// 読み込んだ直後の状態 (履歴を消すときに、ここから写す)。
    fresh: DfTract,
    up: Resampler,
    down: Resampler,
    noisy: Vec<f32>,
    clean: Vec<f32>,
}

impl Denoiser {
    /// モデル (実行ファイルに入っている) を読み込む。`limit_db`: 下げる量の上限 (100 では上限なし)。
    pub fn new(rate: u32, limit_db: f32) -> Result<Denoiser, String> {
        // 局所 SNR のしきい値は、公式のコマンド (deep-filter) の既定値
        let params = RuntimeParams::default_with_ch(1)
            .with_atten_lim(limit_db)
            .with_thresholds(-15.0, 35.0, 35.0);
        let fresh = DfTract::new(DfParams::default(), &params).map_err(|e| format!("{e:#}"))?;
        let model_rate = fresh.sr as u32;
        Ok(Denoiser {
            rate,
            limit_db,
            model: fresh.clone(),
            fresh,
            up: Resampler::new(rate, model_rate),
            down: Resampler::new(model_rate, rate),
            noisy: Vec::new(),
            clean: Vec::new(),
        })
    }

    /// 入力のレートを変える (変わったときは履歴も消す)。
    pub fn set_rate(&mut self, rate: u32) {
        if rate != self.rate {
            self.rate = rate;
            self.up = Resampler::new(rate, self.fresh.sr as u32);
            self.down = Resampler::new(self.fresh.sr as u32, rate);
            self.reset();
        }
    }

    pub fn set_limit_db(&mut self, limit_db: f32) {
        if limit_db != self.limit_db {
            self.limit_db = limit_db;
            self.model.set_atten_lim(limit_db);
            self.fresh.set_atten_lim(limit_db);
        }
    }

    pub fn reset(&mut self) {
        self.model = self.fresh.clone();
        self.up.reset();
        self.down.reset();
    }

    /// ノイズ除去が加える遅れ (ms)。
    pub fn delay_ms(&self) -> f64 {
        let m = &self.fresh;
        let samples = m.fft_size - m.hop_size + m.lookahead * m.hop_size + self.up.delay_out();
        samples as f64 * 1000.0 / m.sr as f64
            + self.down.delay_out() as f64 * 1000.0 / self.rate as f64
    }

    /// 1 ブロック (10 ms の倍数) を、ノイズを除いた音に置き換える。
    pub fn process(&mut self, samples: &mut Vec<f32>) -> Result<(), String> {
        self.noisy.clear();
        self.up.process(samples, &mut self.noisy);
        self.clean.resize(self.noisy.len(), 0.0);
        let hop = self.model.hop_size;
        debug_assert_eq!(self.noisy.len() % hop, 0);
        for (x, y) in self
            .noisy
            .chunks_exact(hop)
            .zip(self.clean.chunks_exact_mut(hop))
        {
            let x = ArrayView2::from_shape((1, hop), x).map_err(|e| e.to_string())?;
            let y = ArrayViewMut2::from_shape((1, hop), y).map_err(|e| e.to_string())?;
            self.model.process(x, y).map_err(|e| format!("{e:#}"))?;
        }
        samples.clear();
        self.down.process(&self.clean, samples);
        Ok(())
    }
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
        let mut d = Denoiser::new(48_000, 100.0).unwrap();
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
        let mut d = Denoiser::new(48_000, 100.0).unwrap();
        d.set_limit_db(12.0);
        let input = noise(3 * 48_000);
        let out = run(&mut d, &input, 4_800);
        let change = db(&out[48_000..]) - db(&input[48_000..]);
        assert!((-13.0..-10.0).contains(&change), "{change} dB");
    }
}
