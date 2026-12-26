"""Instrument the pinned, project-local LLRunner source tree only."""

import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve(strict=True)
tools = Path(__file__).resolve().parent
if root.parent != tools.parents[1] / ".cache/nemo" or not root.name.startswith(
    "source-"
):
    raise ValueError("Expected a project-local build directory")
m = root / "crates/onecat-models/src/mistral5"
e = root / "crates/onecat-engine/src"
c = root / "crates/onecat-cli/src"


def inject(file, before, after):
    assert file.resolve() == file
    s = file.read_text()
    if s.count(before) != 1:
        raise ValueError(
            f"{file}: expected one integration point {before!r}, got {s.count(before)}"
        )
    file.write_text(s.replace(before, after))


shutil.copyfile(tools / "hooks.rs", m / "heretic.rs")
shutil.copyfile(tools / "driver.rs", c / "heretic_driver.rs")
inject(m / "mod.rs", "mod buffers;", "pub mod heretic;\nmod buffers;")
inject(
    e / "lib.rs",
    "pub mod engine;",
    "pub use onecat_models::mistral5::heretic;\npub mod engine;",
)
inject(
    e / "engine/mod.rs",
    "allow_prefix_reuse_base: plan.enable_prefix_cache,",
    "allow_prefix_reuse_base: plan.enable_prefix_cache && !crate::heretic::enabled(),",
)
inject(
    c / "main.rs",
    "use onecat_engine::OnecatEngine;",
    "mod heretic_driver;\nuse onecat_engine::OnecatEngine;",
)
target = "            for (lora_name, lora_path) in &startup_loras {"
inject(
    c / "main.rs",
    target,
    "            if onecat_engine::heretic::enabled() { return heretic_driver::run(&engine).await; }\n"
    + target,
)
# Do not route mutable projection weights through stale M8 copies.
for file, anchor in [
    ("layers.rs", "gdp.o_proj_m8"),
    ("layers.rs", "dense.w2_m8"),
    ("moe.rs", "moe.shared_up_m8"),
    ("moe.rs", "moe.shared_w2_m8"),
    ("moe.rs", "moe.up_proj_m8"),
    ("dsa.rs", "args.dsa.o_proj_m8"),
]:
    target = "let Some(ref m8) = " + anchor
    inject(m / file, target, "!super::heretic::enabled() && " + target)
target = "        let completed = ev.forward_backbone("
inject(
    m / "runner.rs",
    target,
    "        super::heretic::begin(self.shared.ctx.rank,&self.shared.weights,dims.num_tokens,stream)?;\n"
    + target,
)
target = "        }\n        Ok(ForwardOutcome::Completed(self.lm_head.logits_ptr()))"
inject(
    m / "runner.rs",
    target,
    """            super::heretic::finish(self.shared.ctx.rank,lm_rows,
                DevicePtr::from_buf(&self.lm_head.d_logits),self.lm_head.vocab_offset,self.lm_head.vocab_local,stream)?;
"""
    + target,
)
for file, call, weight, x in [
    (
        "layers.rs",
        "gdp.o_proj.forward(",
        "gdp.o_proj",
        "DevicePtr::from_buf(&sc.d_gdp_out)",
    ),
    (
        "layers.rs",
        "dense.w2.forward(",
        "dense.w2",
        "DevicePtr::from_buf(&sc.d_ffn_inter)",
    ),
    ("dsa.rs", "args.dsa.o_proj.forward(", "args.dsa.o_proj", "attn_out_src"),
    (
        "moe.rs",
        "moe.shared_w2.forward(",
        "moe.shared_w2",
        "DevicePtr::from_buf(&sc.d_ffn_inter)",
    ),
    (
        "moe.rs",
        "if let LinearWeight::Fp16 { weight, n, k } = moe.up_proj {",
        "moe.up_proj",
        "up_in",
    ),
]:
    inject(
        m / file,
        call,
        f"super::heretic::input(&{weight}, {x}, stream)?;\n                " + call,
    )
