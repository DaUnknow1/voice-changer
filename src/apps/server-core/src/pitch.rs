//! 入力の声の高さの測定 (話している人の、ふだんの高さ)。画面が、声のモデルの高さに合わせる `pitch_shift` を求めるのに使う。
//!
//! 変換の F0 推定とは別に、変換の前の入力 (ノイズ除去をしていれば、その後) から求める: バックエンドにも F0 の推定器にもよらず、
//! 素通しでも測れる。約 12 kHz に下げ、50 ms のフレームを 20 ms ごとに切り出して、正規化した自己相関の、はっきりした最初の山を周期と
//! する。声のあるフレームの高さを最近の [`KEEP`] 個だけ覚え、その中央値を返す (1 フレームだけの誤りには動かされない)。
use serde::Serialize;
use std::collections::VecDeque;

/// 探す範囲 (Hz)。
const MIN_HZ: f32 = 60.0;
const MAX_HZ: f32 = 450.0;
/// 自己相関の山がこれより低いフレームは使わない (無声音、雑音)。
const CLEAR: f32 = 0.7;
/// 最大の山のこの割合を超える最初の山を周期とする (2 周期分の山を選ばないように)。
const FIRST_PEAK: f32 = 0.88;
/// 最近の大きい音に対して、これより小さいフレーム (パワーの比) と、ほとんど無音のフレームは使わない。
const GATE: f32 = 0.03;
const SILENCE: f32 = 1e-7;
/// フレームの間隔 (秒) と、覚えておく数 (声のある 5 秒。話す時間では 15 秒ほど)、値を出すのに要る数 (1.5 秒)。
const HOP_SEC: f32 = 0.02;
const KEEP: usize = 250;
const ENOUGH: usize = 75;

/// 測った結果。
#[derive(Clone, Copy, Debug, Default, Serialize, PartialEq)]
pub struct PitchStatus {
    /// 入力の声の高さ (Hz、中央値)。声がまだ足りなければ null。
    pub hz: Option<f32>,
    /// 測るのに使った、声のある部分の長さ (秒)。
    pub voiced_sec: f32,
}

pub struct PitchMeter {
    rate: u32,
    /// 何サンプルを平均して 1 つにするか。
    step: usize,
    sum: f32,
    count: usize,
    samples: Vec<f32>,
    loud: f32,
    recent: VecDeque<f32>,
}

impl PitchMeter {
    pub fn new(rate: u32) -> PitchMeter {
        PitchMeter {
            rate,
            step: ((rate as f32 / 12_000.0).round() as usize).max(1),
            sum: 0.0,
            count: 0,
            samples: Vec::new(),
            loud: 0.0,
            recent: VecDeque::with_capacity(KEEP),
        }
    }

    /// 入力のブロック (長さは自由)。レートが変わったら測り直す。
    pub fn process(&mut self, rate: u32, block: &[f32]) {
        if rate != self.rate {
            *self = PitchMeter::new(rate);
        }
        for v in block {
            self.sum += v;
            self.count += 1;
            if self.count == self.step {
                self.samples.push(self.sum / self.step as f32);
                (self.sum, self.count) = (0.0, 0);
            }
        }
        let rate = self.rate as f32 / self.step as f32;
        let (window, hop) = (
            (rate * 0.05).round() as usize,
            (rate * HOP_SEC).round() as usize,
        );
        let mut at = 0;
        while at + window <= self.samples.len() {
            if let Some(hz) = frame_pitch(&self.samples[at..at + window], rate, &mut self.loud) {
                if self.recent.len() == KEEP {
                    self.recent.pop_front();
                }
                self.recent.push_back(hz);
            }
            at += hop;
        }
        self.samples.drain(..at);
    }

    pub fn status(&self) -> PitchStatus {
        let n = self.recent.len();
        let hz = (n >= ENOUGH).then(|| {
            let mut all: Vec<f32> = self.recent.iter().copied().collect();
            let (_, middle, _) = all.select_nth_unstable_by(n / 2, f32::total_cmp);
            (*middle * 10.0).round() / 10.0
        });
        PitchStatus {
            hz,
            voiced_sec: (n as f32 * HOP_SEC * 10.0).round() / 10.0,
        }
    }
}

/// 1 フレームの高さ (Hz)。声が無い、またははっきりしなければ None。`loud`: 最近の大きい音のパワー。
fn frame_pitch(frame: &[f32], rate: f32, loud: &mut f32) -> Option<f32> {
    let n = frame.len();
    let mean = frame.iter().sum::<f32>() / n as f32;
    let x: Vec<f32> = frame.iter().map(|v| v - mean).collect();
    let power = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
    *loud = power.max(*loud * 0.995);
    if power < SILENCE || power < GATE * *loud {
        return None;
    }
    let (shortest, longest) = ((rate / MAX_HZ) as usize, (rate / MIN_HZ).ceil() as usize);
    // 両端の山を見分けられるように、1 つずつ外側まで求める
    let first = shortest - 1;
    let total = power * n as f32;
    let (mut head, mut tail) = (total, total);
    for v in &x[n - first + 1..] {
        head -= v * v;
    }
    for v in &x[..first - 1] {
        tail -= v * v;
    }
    let similar: Vec<f32> = (first..=longest + 1)
        .map(|lag| {
            head -= x[n - lag] * x[n - lag];
            tail -= x[lag - 1] * x[lag - 1];
            let both: f32 = x[..n - lag].iter().zip(&x[lag..]).map(|(a, b)| a * b).sum();
            2.0 * both / (head + tail).max(1e-12)
        })
        .collect();
    let inside = &similar[1..similar.len() - 1];
    let best = inside.iter().fold(0f32, |m, v| m.max(*v));
    if best < CLEAR {
        return None;
    }
    let peak = similar
        .windows(3)
        .position(|w| w[1] >= FIRST_PEAK * best && w[1] >= w[0] && w[1] >= w[2])?;
    // 3 点を通る放物線の頂点
    let (a, b, c) = (similar[peak], similar[peak + 1], similar[peak + 2]);
    let bend = a - 2.0 * b + c;
    let shift = if bend < 0.0 {
        (a - c) / (2.0 * bend)
    } else {
        0.0
    };
    Some(rate / ((first + peak + 1) as f32 + shift))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    /// 声に似た音 (倍音、音節ごとの区切れ、少し動く高さ) と雑音。
    fn voice(rate: u32, hz: f32, sec: f32, level: f32, noise: f32) -> Vec<f32> {
        let (mut phase, mut seed) = (0f32, 1u32);
        (0..(rate as f32 * sec) as usize)
            .map(|i| {
                let t = i as f32 / rate as f32;
                phase = (phase + hz * (1.0 + 0.05 * (TAU * 0.8 * t).sin()) / rate as f32).fract();
                let tone: f32 = (1..12)
                    .map(|k| (TAU * k as f32 * phase).sin() / k as f32)
                    .sum();
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let hiss = (seed >> 8) as f32 / (1 << 23) as f32 - 1.0;
                level * ((TAU * 3.0 * t).sin().max(0.0) * tone + noise * hiss)
            })
            .collect()
    }

    fn measure(rate: u32, sound: &[f32], block: usize) -> PitchStatus {
        let mut m = PitchMeter::new(rate);
        for b in sound.chunks(block) {
            m.process(rate, b);
        }
        m.status()
    }

    #[test]
    fn finds_the_pitch_of_a_voice() {
        for rate in [16_000u32, 44_100, 48_000] {
            for hz in [75.0f32, 110.0, 132.0, 210.0, 330.0] {
                for (level, noise) in [(0.2, 0.0), (0.2, 0.2), (0.003, 0.05)] {
                    let sound = voice(rate, hz, 5.0, level, noise);
                    let got = measure(rate, &sound, rate as usize / 4);
                    let found = got.hz.unwrap_or(0.0);
                    assert!(
                        (found / hz - 1.0).abs() < 0.02,
                        "{rate} {hz} {level} {noise}: {got:?}"
                    );
                    // 渡し方の区切りでは変わらない
                    assert_eq!(measure(rate, &sound, 777), got);
                }
            }
        }
    }

    #[test]
    fn needs_a_voice() {
        let none = PitchStatus::default();
        assert_eq!(measure(48_000, &[0.0; 96_000], 480), none);
        let hiss: Vec<f32> = voice(48_000, 100.0, 5.0, 1.0, 1.0)
            .iter()
            .zip(voice(48_000, 100.0, 5.0, 1.0, 0.0))
            .map(|(a, b)| 0.1 * (a - b))
            .collect();
        assert!(measure(48_000, &hiss, 12_000).hz.is_none());
        let short = measure(48_000, &voice(48_000, 120.0, 1.0, 0.2, 0.0), 12_000);
        assert!(
            short.hz.is_none() && short.voiced_sec > 0.1,
            "まだ足りない: {short:?}"
        );
    }

    #[test]
    fn follows_the_next_speaker_and_the_rate() {
        let mut m = PitchMeter::new(48_000);
        m.process(48_000, &voice(48_000, 110.0, 20.0, 0.2, 0.0));
        assert!((m.status().hz.unwrap() - 110.0).abs() < 2.0);
        m.process(48_000, &voice(48_000, 210.0, 20.0, 0.2, 0.0));
        let now = m.status();
        assert!((now.hz.unwrap() - 210.0).abs() < 4.0, "{now:?}");
        assert!(now.voiced_sec <= KEEP as f32 * HOP_SEC);
        m.process(44_100, &[]);
        assert_eq!(m.status(), PitchStatus::default());
    }
}
