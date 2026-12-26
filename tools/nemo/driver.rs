// Private pipe for one Heretic process. No HTTP listener, tokenizer or sampling proxy.
use anyhow::{Context, Result, ensure};
use onecat_engine::{FinishReason, OnecatEngine, SamplingParams, heretic};
use onecat_serve::chat_template::{
    ChatTemplateRenderer, RenderOptions, TemplateFamily, TemplateMessage,
};
use serde_json::{Value, json};
use std::io::{self, BufRead, Write};

fn reply(v: Value) -> Result<()> {
    let mut out = io::stdout().lock();
    writeln!(out, "HERETIC {v}")?;
    out.flush()?;
    Ok(())
}

pub async fn run(engine: &OnecatEngine) -> Result<()> {
    let plan = engine.plan();
    ensure!(
        plan.max_concurrency == 1
            && !plan.enable_prefix_cache
            && engine.config().tp_size == 4
            && engine.config().mtp_steps == 0
            && engine.model_config().vocab_size == 262144,
        "Heretic requires single-request NemoChonk TP4 without MTP or prefix reuse"
    );
    let renderer =
        ChatTemplateRenderer::from_template_str(None, "<s>", "</s>", TemplateFamily::Mistral5);
    reply(json!({"ready":1,"prefill":plan.prefill_chunk,"context":plan.max_context}))?;
    for line in io::stdin().lock().lines() {
        let req: Value = serde_json::from_str(&line?)?;
        let string = |key: &str| req[key].as_str().context("missing text field");
        let mode = string("mode")?;
        let changes: Vec<String> = serde_json::from_value(req["changes"].clone())?;
        let messages = [
            TemplateMessage::simple("system", string("system")?),
            TemplateMessage::simple("user", string("user")?),
        ];
        let rendered = renderer.render(
            &messages,
            &RenderOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                ..Default::default()
            },
        );
        let tokens = engine.encode_raw(&(rendered.text + string("prefix")?))?;
        let n = tokens.len();
        let limit = req["max_tokens"].as_u64().context("missing max_tokens")? as usize;
        ensure!(
            (1..=4096).contains(&limit)
                && n + limit <= plan.max_context
                && n <= plan.prefill_chunk
                && (mode == "generate" || limit == 1),
            "unsupported token lengths (input {n}, output {limit}, prefill {}, context {})",
            plan.prefill_chunk,
            plan.max_context
        );
        heretic::arm(mode, n, changes)?;
        let mut handle = engine.submit(
            tokens,
            SamplingParams {
                max_tokens: limit,
                ..Default::default()
            },
        );
        let mut ids = Vec::new();
        loop {
            let item = handle.next_token().await.context("incomplete generation")?;
            ensure!(
                item.token_id >= 0
                    && item.cached_tokens == 0
                    && item.finish_reason != Some(FinishReason::Cancelled)
                    && !item.finish_reason.is_some_and(FinishReason::is_error),
                "failed or cached request ({:?}, {} cached)",
                item.finish_reason,
                item.cached_tokens
            );
            ids.push(item.token_id);
            if item.finish_reason.is_some() {
                break;
            }
        }
        heretic::check_done()?;
        let text = engine.decode(&ids)?;
        reply(json!({"text":text,"tokens":ids.len(),"first":ids[0],"input":n}))?;
    }
    Ok(())
}
