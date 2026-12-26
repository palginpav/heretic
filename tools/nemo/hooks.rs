// Private, single-request instrumentation for the LLRunner Mistral5 TP4 runner.
// All pointers come from the resident model. The protocol accepts tensor names only.
use super::types::{Mistral5FfnWeights as Ffn, Mistral5MixerWeights as Mixer, Mistral5Weights};
use crate::LinearWeight;
use anyhow::{Result, bail, ensure};
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatStream, mem};
use std::{
    cell::RefCell,
    collections::HashMap,
    fs::File,
    io::{Read, Write},
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicU8, Ordering},
    },
};

#[derive(Clone)]
struct Job {
    tokens: usize,
    mode: String,
    changes: Vec<String>,
}
static PENDING: Mutex<[Option<Job>; 4]> = Mutex::new([None, None, None, None]);
static DONE: AtomicU8 = AtomicU8::new(0);

pub fn enabled() -> bool {
    static ENABLE: OnceLock<bool> = OnceLock::new();
    *ENABLE.get_or_init(|| std::env::var("HERETIC_NEMO_PIPE").as_deref() == Ok("1"))
}

pub fn arm(mode: &str, tokens: usize, changes: Vec<String>) -> Result<()> {
    ensure!(
        enabled() && matches!(mode, "capture" | "logits" | "generate"),
        "bad Heretic mode"
    );
    ensure!(
        changes.len() <= 100 && (2..=4096).contains(&tokens),
        "bad Heretic request size"
    );
    let mut pending = PENDING
        .lock()
        .map_err(|_| anyhow::anyhow!("rank queue poisoned"))?;
    ensure!(
        pending.iter().all(Option::is_none),
        "unfinished Heretic request"
    );
    DONE.store(0, Ordering::Release);
    pending.fill(Some(Job {
        tokens,
        mode: mode.into(),
        changes,
    }));
    Ok(())
}

pub fn check_done() -> Result<()> {
    ensure!(
        DONE.load(Ordering::Acquire) == 15,
        "missing NemoChonk rank completion"
    );
    Ok(())
}

struct Active {
    rank: usize,
    mode: String,
    tokens: usize,
    writers: HashMap<u64, (String, usize)>,
    layout: Vec<(String, usize)>,
    bytes: Vec<u8>,
}
thread_local! {
    static ACTIVE: RefCell<Option<Active>> = const { RefCell::new(None) };
}

fn projections(weights: &Mistral5Weights) -> Result<HashMap<String, (DevicePtr, usize)>> {
    let mut out = HashMap::new();
    let mut insert = |i: usize, suffix: &str, w: &LinearWeight, width: usize| -> Result<()> {
        let LinearWeight::Fp16 { weight, n, k } = w else {
            bail!("non-FP16 writer {i}.{suffix}")
        };
        ensure!(
            *n == 3072 && *k as usize == width / 4 && !weight.is_null(),
            "invalid TP4 projection {i}.{suffix}: n={n}, k={k}"
        );
        let name = format!("layers.{i}.{suffix}.weight");
        ensure!(
            out.insert(name, (*weight, width / 4)).is_none(),
            "duplicate projection"
        );
        Ok(())
    };
    for block in &weights.blocks {
        let i = block.spec.mixer_sublayer;
        match &block.mixer {
            Mixer::Gdp(g) => insert(i, "attention.wo", &g.o_proj, 1536)?,
            Mixer::Dsa(d) => insert(i, "attention.wo", &d.o_proj, 4096)?,
        }
        match &block.ffn {
            Ffn::Dense(d) => insert(i + 1, "ffn.ffn.w2", &d.w2, 12288)?,
            Ffn::LatentMoE(m) => {
                insert(i, "shared_experts.w2", &m.shared_w2, 4096)?;
                insert(i, "routed_expert_up_proj", &m.up_proj, 768)?;
            }
            Ffn::None => (),
        }
    }
    ensure!(
        weights.blocks.len() == 40 && out.len() == 100,
        "unsupported NemoChonk topology"
    );
    Ok(out)
}

pub(super) fn begin(
    rank: usize,
    weights: &Mistral5Weights,
    rows: i32,
    stream: OnecatStream,
) -> Result<()> {
    if !enabled() || rows <= 1 {
        return Ok(());
    }
    ensure!(rank < 4, "requires TP4");
    let item = PENDING
        .lock()
        .map_err(|_| anyhow::anyhow!("rank queue poisoned"))?[rank]
        .take();
    let Some(job) = item else { return Ok(()) };
    ensure!(
        rows as usize == job.tokens,
        "split/cached prefill: got {rows}, expected {}",
        job.tokens
    );
    let writers = if job.mode == "capture" || !job.changes.is_empty() {
        projections(weights)?
    } else {
        HashMap::new()
    };
    if !job.changes.is_empty() {
        let mut f = File::open(format!("edit-{rank}.bin"))?;
        let mut buf = Vec::new();
        for name in &job.changes {
            let &(ptr, k) = writers
                .get(name)
                .ok_or_else(|| anyhow::anyhow!("unknown writer {name}"))?;
            buf.resize(3072 * k * 2, 0u8);
            f.read_exact(&mut buf)?;
            mem::memcpy_h2d_slice_async(DeviceMutPtr::from_raw_u64(ptr.as_u64()), &buf, stream)?;
            mem::stream_sync(stream)?;
        }
        ensure!(f.read(&mut [0u8])? == 0, "extra edit data");
    }
    let writers = if job.mode == "capture" {
        writers
            .into_iter()
            .map(|(name, (p, k))| (p.as_u64(), (name, k)))
            .collect()
    } else {
        HashMap::new()
    };
    ACTIVE.with(|s| {
        s.replace(Some(Active {
            rank,
            mode: job.mode,
            tokens: job.tokens,
            writers,
            layout: vec![],
            bytes: vec![],
        }))
    });
    Ok(())
}

pub(super) fn input(weight: &LinearWeight, x: DevicePtr, stream: OnecatStream) -> Result<()> {
    if !enabled() {
        return Ok(());
    }
    ACTIVE.with(|slot| {
        let mut s = slot.borrow_mut();
        let Some(a) = s.as_mut() else { return Ok(()) };
        if a.mode != "capture" {
            return Ok(());
        }
        let LinearWeight::Fp16 { weight, .. } = weight else {
            bail!("expected an FP16 weight")
        };
        let (name, k) = a
            .writers
            .remove(&weight.as_u64())
            .ok_or_else(|| anyhow::anyhow!("unknown or repeated capture"))?;
        let start = a.bytes.len();
        a.bytes.resize(start + 2 * k, 0);
        mem::memcpy_d2h_slice_async(
            &mut a.bytes[start..],
            x.byte_add((a.tokens - 1) * k * 2),
            stream,
        )?;
        mem::stream_sync(stream)?;
        a.layout.push((name, k));
        Ok(())
    })
}

pub(super) fn finish(
    rank: usize,
    rows: i32,
    logits: DevicePtr,
    offset: i32,
    width: i32,
    stream: OnecatStream,
) -> Result<()> {
    if !enabled() {
        return Ok(());
    }
    let Some(mut a) = ACTIVE.with(|s| s.take()) else {
        return Ok(());
    };
    ensure!(
        a.rank == rank && rows == 1,
        "unexpected completion shape: {rows}"
    );
    if a.mode == "capture" {
        ensure!(
            a.writers.is_empty() && a.layout.len() == 100,
            "incomplete capture {}",
            a.layout.len()
        );
    } else if a.mode == "logits" {
        ensure!(
            width == 65536 && offset == rank as i32 * width && !logits.is_null(),
            "invalid vocabulary shard"
        );
        a.bytes.resize(width as usize * 2, 0);
        mem::memcpy_d2h_slice_async(&mut a.bytes, logits, stream)?;
        mem::stream_sync(stream)?;
        a.layout.push(("logits".into(), width as usize));
    }
    if !a.bytes.is_empty() {
        let mut f = File::create(format!("result-{rank}.bin"))?;
        serde_json::to_writer(&mut f, &a.layout)?;
        f.write_all(b"\n")?;
        f.write_all(&a.bytes)?;
    }
    DONE.fetch_or(1 << rank, Ordering::Release);
    Ok(())
}
